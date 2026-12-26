"""Split transcripts and notes into the small numbered pieces both models work on."""
import re

MAX_WORDS = 40
SPEAKER = re.compile(r"^\W*(doctor|dr|clinician|gp|patient|guest[\w ]*|nurse|mother|father|parent|carer)\b[^:\]]{0,20}[:\]]\s*", re.I)


def units(transcript):
    """Transcript -> [{"speaker", "text"}], at most about MAX_WORDS words each, in spoken order."""
    out = []
    for line in transcript.splitlines():
        m = SPEAKER.match(line)
        # Speech tags such as <UNSURE> are transcriber mark-up, not words; keep what they wrap.
        text = re.sub(r"<[^>]*>", " ", line[m.end():] if m else line)
        text = re.sub(r"\s+([,.?!'])", r"\1", " ".join(text.split()))
        if not re.search(r"\w", text):
            continue
        who = m[1].lower() if m else (out[-1]["speaker"] if out else "unknown")
        who = "doctor" if who in ("dr", "clinician", "gp") else who
        buf = []
        for s in re.split(r"(?<=[.?!])\s+", text):
            if buf and len(" ".join(buf + [s]).split()) > MAX_WORDS:
                out.append({"speaker": who, "text": " ".join(buf)})
                buf = []
            buf.append(s)
        out.append({"speaker": who, "text": " ".join(buf)})
    return out


def note_spans(note):
    """Character spans of the note's sentences, so one can be deleted without touching the rest."""
    spans = []
    for line in re.finditer(r"[^\n]+", note):
        start = line.start()
        for end in [m.end() for m in re.finditer(r"[.?!](?=\s+[A-Z])", line[0])] + [len(line[0])]:
            a, b = start, line.start() + end
            while a < b and note[a].isspace():
                a += 1
            if re.search(r"\w", note[a:b]):
                spans.append((a, b))
            start = b
    return spans


def delete_spans(note, spans):
    for a, b in sorted(spans, reverse=True):
        note = note[:a].rstrip(" ") + (" " if note[b:b + 1] not in ("", "\n") and a and note[a - 1] != "\n" else "") + note[b:].lstrip(" ")
    return re.sub(r"\n{3,}", "\n\n", note).strip()


_TAG = re.compile(r"[,.\s]*\b(okay|ok|all right|alright|right|yeah|you know)\s*\?+\s*$", re.I)
_FILLER = re.compile(
    r"\b(mm-?hmm|mm|uh-huh|uh|um|hmm|oh|ah|okay|ok|all right|alright|right|sure|yes|yeah|yep|yup|no|nope|perfect|great|good|nice|"
    r"thanks?|thank you|you got it|got it|sounds good|that sounds good|i see|i understand|bye|hi|hello|well|so|and|please|doctor)\b", re.I)


def is_question(text):
    return _TAG.sub("", text).rstrip().endswith("?")


def informative(us):
    """Indexes of lines that can carry a fact.

    A question is skipped because its answer line keeps it as context. A bare 'yes' or 'no' counts only as an answer.
    """
    keep = []
    for i, u in enumerate(us):
        answered = is_question(u["text"]) and i + 1 < len(us) and us[i + 1]["speaker"] != u["speaker"]
        is_answer = i > 0 and is_question(us[i - 1]["text"]) and us[i - 1]["speaker"] != u["speaker"]
        words = re.findall(r"\w+", _FILLER.sub(" ", _TAG.sub("", u["text"])))
        if not answered and (len(words) >= 3 or is_answer):
            keep.append(i)
    return keep


def is_heading(sentence):
    s = sentence.strip()
    return s.isupper() or (s.endswith(":") and len(s.split()) <= 6)
