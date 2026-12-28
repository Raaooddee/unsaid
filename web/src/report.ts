// Every number shown here is read from the evaluation output. Published rows are cited, not measured by us.
type Rate = { n: number; caught: number; ci: number[] };
export type Report = {
  omissions: Rate;
  flagged: number;
  also_flagged_when_complete: number;
  by_source: Record<string, Rate>;
  false_alarms: { n: number; rate: number; ci: number[] };
  by_severity: Record<string, Rate>;
  by_trace: Record<string, Rate>;
  download_mb: number;
};
export type Comparison = Record<"v1" | "v2", { "caught_at_6.2": number }> & { visits: number };
type El = (tag: string, props?: Record<string, unknown>, ...kids: (Node | string)[]) => HTMLElement;

const pct = (x: number) => `${(100 * x).toFixed(1)}%`;
const PAPER = "https://arxiv.org/abs/2608.31016";
const PUBLISHED = [
  { name: "GPT-5.4, tuned prompt with extra reasoning", caught: 0.369, fa: 0.062 },
  { name: "GPT-5.4, fact list then check", caught: 0.246, fa: 0.027 },
  { name: "GPT-5.4, best simple judge", caught: 0.083, fa: 0.065 },
];
const HEAD = PUBLISHED[0];

function headline(r: Report): string {
  const fair = r.false_alarms.rate <= HEAD.fa + 0.0005;
  if (r.omissions.caught > HEAD.caught && fair) return `It caught ${pct(r.omissions.caught)} of omissions, more than the best published method`;
  return `It caught ${pct(r.omissions.caught)} of omissions. The best published method catches ${pct(HEAD.caught)}`;
}

export function renderReport(r: Report, c: Comparison, results: HTMLElement, limits: HTMLElement, el: El) {
  const row = (name: string, caught: string, fa: string, us = false) =>
    el("tr", us ? { className: "us" } : {}, el("td", { textContent: name }), el("td", { textContent: caught }), el("td", { textContent: fa }));
  const head = el("tr", {}, ...["Method", "Omissions caught", "False alarms on complete notes"].map((t) => el("th", { textContent: t, scope: "col" })));
  results.replaceChildren(
    el("h2", { textContent: headline(r) }),
    el("p", {}, "Tested on ", el("a", { href: "https://huggingface.co/datasets/ComposoAI/OmissionBench", textContent: "OmissionBench" }),
      `: ${r.omissions.n} notes with one fact removed and ${r.false_alarms.n} complete ones. The alarm cutoff was fixed before the test. A first run caught 13.3% at the same false alarms; it was repeated, with the same models and cutoffs, after a fix to how the models run in the browser. The GPT-5.4 rows are from `,
      el("a", { href: PAPER, textContent: "the paper that made the benchmark" }), "; we did not run them."),
    el("div", { className: "scroll" }, el("table", {}, el("thead", {}, head), el("tbody", {},
      row("Unsaid, two small models in your browser", pct(r.omissions.caught), pct(r.false_alarms.rate), true),
      ...PUBLISHED.map((p) => row(p.name, pct(p.caught), pct(p.fa)))))),
    el("p", { textContent: `95% intervals: ${pct(r.omissions.ci[0])} to ${pct(r.omissions.ci[1])} caught, ${pct(r.false_alarms.ci[0])} to ${pct(r.false_alarms.ci[1])} false alarms. On clinically critical omissions it caught ${pct(r.by_severity.critical.caught)}.` }),
  );
  results.append(
    el("p", { textContent: `That number flatters it. Of the ${r.flagged} incomplete notes it flagged, ${r.also_flagged_when_complete} were also flagged before the fact was removed, so only ${r.flagged - r.also_flagged_when_complete} alerts were caused by the omission.` }),
    el("p", { textContent: `A second version looked better in practice but not on ${c.visits} visits neither version had seen: it caught ${pct(c.v2["caught_at_6.2"])} of removed facts and this one ${pct(c.v1["caught_at_6.2"])}, both within 6.2% false alarms. The rule was set beforehand, so this version stayed.` }),
  );
  limits.replaceChildren(
    el("h2", { textContent: "Where it falls short" }),
    el("ul", {},
      ...[
        `It misses most omissions, so a quiet result means little. When part of the missing fact survived elsewhere in the note, it caught ${pct(r.by_trace["partial-strong"].caught)}.`,
        `Results depend heavily on the kind of visit: ${pct(r.by_source.primock.caught)} caught on one set of acted visits, ${pct(r.by_source.aci.caught)} on another.`,
        "The \"also not mentioned\" list is right about 6 times in 10 on practice visits, so treat it as a list to skim.",
        "It only looks for things left out. It does not catch facts that were made up or changed.",
        "It learned what counts as important from an open AI model, not from clinicians.",
        "The benchmark uses acted and written visits in English, not real patients.",
      ].map((textContent) => el("li", { textContent }))),
  );
}
