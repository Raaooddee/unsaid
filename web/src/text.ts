// Port of unsaid/text.py. test/parity.test.ts checks both give identical output on the same visits.
export type Unit = { speaker: string; text: string };

const MAX_WORDS = 40;
const SPEAKER = /^\W*(doctor|dr|clinician|gp|patient|guest[\w ]*|nurse|mother|father|parent|carer)\b[^:\]]{0,20}[:\]]\s*/i;
const TAG = /[,.\s]*\b(okay|ok|all right|alright|right|yeah|you know)\s*\?+\s*$/i;
const FILLER =
  /\b(mm-?hmm|mm|uh-huh|uh|um|hmm|oh|ah|okay|ok|all right|alright|right|sure|yes|yeah|yep|yup|no|nope|perfect|great|good|nice|thanks?|thank you|you got it|got it|sounds good|that sounds good|i see|i understand|bye|hi|hello|well|so|and|please|doctor)\b/gi;

const words = (s: string) => s.split(/\s+/).filter(Boolean);

export function units(transcript: string): Unit[] {
  const out: Unit[] = [];
  for (const line of transcript.split(/\r\n|\r|\n/)) {
    const m = SPEAKER.exec(line);
    const text = words((m ? line.slice(m[0].length) : line).replace(/<[^>]*>/g, " "))
      .join(" ")
      .replace(/\s+([,.?!'])/g, "$1");
    if (!/\w/.test(text)) continue;
    let who = m ? m[1].toLowerCase() : (out.at(-1)?.speaker ?? "unknown");
    if (["dr", "clinician", "gp"].includes(who)) who = "doctor";
    let buf: string[] = [];
    for (const s of text.split(/(?<=[.?!])\s+/)) {
      if (buf.length && words([...buf, s].join(" ")).length > MAX_WORDS) {
        out.push({ speaker: who, text: buf.join(" ") });
        buf = [];
      }
      buf.push(s);
    }
    out.push({ speaker: who, text: buf.join(" ") });
  }
  return out;
}

const isQuestion = (t: string) => t.replace(TAG, "").trimEnd().endsWith("?");

/** Lines that can carry a fact: questions are kept only as context for their answer. */
export function informative(us: Unit[]): number[] {
  return us.flatMap((u, i) => {
    const next = us[i + 1];
    const prev = us[i - 1];
    const answered = isQuestion(u.text) && next && next.speaker !== u.speaker;
    const isAnswer = prev && isQuestion(prev.text) && prev.speaker !== u.speaker;
    const content = u.text.replace(TAG, "").replace(FILLER, " ").match(/\w+/g) ?? [];
    return !answered && (content.length >= 3 || isAnswer) ? [i] : [];
  });
}

export function context(us: Unit[], i: number): string {
  const prev = i ? `${us[i - 1].speaker}: ${us[i - 1].text}\n` : "";
  return `${prev}>> ${us[i].speaker}: ${us[i].text}`;
}

/** Why this pair cannot be checked, or "" when it can. Asked before any model is downloaded. */
export function inputProblem(transcript: string, note: string): string {
  if (!informative(units(transcript)).length) return "There is nothing to check in that visit. Start each line with who is speaking.";
  return /\w/.test(note) ? "" : "Add the note to compare against.";
}
