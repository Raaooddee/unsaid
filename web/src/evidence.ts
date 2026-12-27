// Port of unsaid/evidence.py; test/parity.test.ts checks that both pick the same sentences.
function noteSentences(note: string): string[] {
  const out: string[] = [];
  for (const line of note.match(/[^\n]+/g) ?? []) {
    let start = 0;
    for (const end of [...[...line.matchAll(/[.?!](?=\s+[A-Z])/g)].map((m) => m.index + 1), line.length]) {
      const s = line.slice(start, end).trimStart();
      if (/[\p{L}\p{N}_]/u.test(s)) out.push(s);
      start = end;
    }
  }
  return out;
}

const stems = (text: string) => new Set((text.toLowerCase().match(/[a-z]{3,}|[0-9]+/g) ?? []).map((w) => w.slice(0, 5)));
const COMMON = stems(
  "the and you have that this for with was are but not has had she her him his they your like just okay yeah know going " +
    "really been about will what when then from there were patient doctor",
);
const words = (text: string) => new Set([...stems(text)].filter((w) => !COMMON.has(w)));

/** The note sentences that best match a line by shared rare words, in note order. */
export function evidence(note: string, line: string, keep: number): string {
  const sents = noteSentences(note);
  if (sents.length <= keep) return sents.join("\n");
  const docs = sents.map(words);
  const seen = new Map<string, number>();
  for (const d of docs) for (const w of d) seen.set(w, (seen.get(w) ?? 0) + 1);
  const q = [...words(line)].sort();
  const score = docs.map((d) => q.reduce((s, w) => (d.has(w) ? s + Math.log(1 + docs.length / seen.get(w)!) : s), 0) / (1 + 0.02 * d.size));
  const best = docs.map((_, i) => i).sort((a, b) => score[b] - score[a] || a - b).slice(0, keep);
  return best.sort((a, b) => a - b).map((i) => sents[i]).join("\n");
}
