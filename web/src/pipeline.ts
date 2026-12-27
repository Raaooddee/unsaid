// Port of unsaid/pipeline.py: turn the two models' scores into alerts and a quiet list.
export type Omission = { line: number; harm: number; missing: number; tier: "alert" | "minor" };
export type Cutoffs = { alert_at: number; minor_at: number; top_k: number };
export type Result = { omissions: Omission[]; lines_checked: number };

export const missing = (z: number) => 1 / (1 + Math.exp(Math.max(-60, Math.min(60, z))));

export function rank(lines: number[], harm: number[], noted: number[], z: number[], cut: Cutoffs): Omission[] {
  return lines
    .flatMap((line, i): Omission[] => {
      const m = missing(z[i]);
      const tier = harm[i] * noted[i] * m >= cut.alert_at ? "alert" : noted[i] * m >= cut.minor_at ? "minor" : null;
      return tier ? [{ line, harm: harm[i], missing: m, tier }] : [];
    })
    .sort((a, b) => +(b.tier === "alert") - +(a.tier === "alert") || b.harm * b.missing - a.harm * a.missing);
}
