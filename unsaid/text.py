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
