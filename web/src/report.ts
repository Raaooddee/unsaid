// Every number shown here is read from the evaluation output. Published rows are cited, not measured by us.
type Rate = { n: number; caught: number; ci: number[] };
export type Report = {
  omissions: Rate;
  false_alarms: { n: number; rate: number; ci: number[] };
  by_severity: Record<string, Rate>;
  by_trace: Record<string, Rate>;
  download_mb: number;
};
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

export function renderReport(r: Report, results: HTMLElement, limits: HTMLElement, el: El) {
  const row = (name: string, caught: string, fa: string, us = false) =>
    el("tr", us ? { className: "us" } : {}, el("td", { textContent: name }), el("td", { textContent: caught }), el("td", { textContent: fa }));
  const head = el("tr", {}, ...["Method", "Omissions caught", "False alarms on complete notes"].map((t) => el("th", { textContent: t, scope: "col" })));
  results.replaceChildren(
    el("h2", { textContent: headline(r) }),
    el("p", {}, "Tested once on ", el("a", { href: "https://huggingface.co/datasets/ComposoAI/OmissionBench", textContent: "OmissionBench" }),
      `: ${r.omissions.n} notes with one fact removed and ${r.false_alarms.n} complete ones. The alarm cutoff was fixed before the test. The GPT-5.4 rows are from `,
      el("a", { href: PAPER, textContent: "the paper that made the benchmark" }), "; we did not run them."),
    el("div", { className: "scroll" }, el("table", {}, el("thead", {}, head), el("tbody", {},
      row("Unsaid, two small models in your browser", pct(r.omissions.caught), pct(r.false_alarms.rate), true),
      ...PUBLISHED.map((p) => row(p.name, pct(p.caught), pct(p.fa)))))),
    el("p", { textContent: `95% intervals: ${pct(r.omissions.ci[0])} to ${pct(r.omissions.ci[1])} caught, ${pct(r.false_alarms.ci[0])} to ${pct(r.false_alarms.ci[1])} false alarms. On clinically critical omissions it caught ${pct(r.by_severity.critical.caught)}.` }),
  );
  limits.replaceChildren(
    el("h2", { textContent: "Where it falls short" }),
    el("ul", {},
      ...[
        `It misses most subtle cases. When the missing fact was repeated elsewhere in the note, it caught ${pct(r.by_trace["partial-strong"].caught)}.`,
        "The \"also not mentioned\" list is right about 6 times in 10 on practice visits, so treat it as a list to skim.",
        "It only looks for things left out. It does not catch facts that were made up or changed.",
        "It learned what counts as important from an open AI model, not from clinicians.",
        "The benchmark uses acted and written visits in English, not real patients.",
      ].map((textContent) => el("li", { textContent }))),
  );
}
