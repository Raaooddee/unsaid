"""Score version 1 and version 2 once on the locked visits, under the rules in data/fresh_visits.json.

  python scripts/compare_versions.py score    both versions on the same notes, same device
  python scripts/compare_versions.py report
"""
import argparse
import json
import random

import numpy as np

from scripts.evaluate import ROOT, RUNS, alert_score, committed, score_notes
from scripts.train_checker import visits
from unsaid.examples import variants
from unsaid.pipeline import missing_probability

RULES = ROOT / "data/fresh_visits.json"
VERSIONS = {"v1": ("models/checker", ROOT / "data/thresholds.json"), "v2": ("models/checker2", ROOT / "data/thresholds.v2.json")}
BUDGET = 0.062


def notes():
    items, truth = [], {}
    for v in visits("fresh"):
        for k, (note, missing, _) in enumerate(variants(v, random.Random(f"fresh-{v['id'].removeprefix('fresh-')}"), 3)):
            items.append((v["id"], v["units"], f"{v['id']}#{k}", note))
            truth[f"{v['id']}#{k}"] = [f["units"][0] for f in missing]
    return items, truth


def score(device):
    if not all(map(committed, [RULES, *(c for _, c in VERSIONS.values())])):
        raise SystemExit("commit the rules and both sets of cutoffs first")
    items, truth = notes()
    for name, (path, cut) in VERSIONS.items():
        out = RUNS / f"fresh_{name}.json"
        if out.exists():
            raise SystemExit(f"{out} exists: the locked visits are scored once")
        recs, sec = score_notes(items, ROOT / path, ROOT / "models/finder", device, name, keep=json.loads(cut.read_text()).get("evidence", 0))
        for r in recs:
            r["missing"] = truth[r["note"]]
        out.write_text(json.dumps({"seconds_per_note": sec, "device": device, "records": recs}))


def caught_within(bad, clean, budget):
    """Share of bad notes scoring above every clean note but the few the budget allows. Same answer as scoring.detection_at, fast enough to resample."""
    return float(np.mean(np.asarray(bad) > np.sort(clean)[::-1][int(budget * len(clean) + 1e-9)]))


def measures(by_visit, cut, picked):
    """by_visit: {visit: (complete note, [notes with a fact removed])}; picked may repeat visits."""
    clean = [by_visit[v][0]["score"] for v in picked]
    bad = [(r["score"], by_visit[v][0]["score"], r) for v in picked for r in by_visit[v][1]]
    fires = lambda s: s >= cut["alert_at"]
    flagged = [r for s, _, r in bad if fires(s)]
    return {
        "caught_at_6.2": caught_within([s for s, _, _ in bad], clean, BUDGET),
        "caught_at_own_cutoff": float(np.mean([fires(s) for s, _, _ in bad])),
        "false_alarms_at_own_cutoff": float(np.mean([fires(s) for s in clean])),
        "caused_by_removal": float(np.mean([fires(s) and not fires(c) for s, c, _ in bad])),
        "flagged_with_right_line_on_top": float(np.mean([r["top"] in r["missing"] for r in flagged])) if flagged else 0.0,
    }


def report():
    out, data = {}, {}
    for name, (_, cut) in VERSIONS.items():
        doc = json.loads((RUNS / f"fresh_{name}.json").read_text())
        by = {}
        for r in doc["records"]:
            r["score"] = alert_score(r)
            r["top"] = r["lines"][int(np.argmax([h * n * missing_probability(z) for h, n, z in zip(r["harm"], r["noted"], r["z"])]))]
            by.setdefault(r["visit"], [None, []])
            if r["missing"]:
                by[r["visit"]][1].append(r)
            else:
                by[r["visit"]][0] = r
        data[name] = (by, json.loads(cut.read_text()))
        out[name] = measures(*data[name], list(by)) | {"seconds_per_note": doc["seconds_per_note"], "device": doc["device"]}
    names = sorted(data["v1"][0])
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(2000):
        pick = list(rng.choice(names, len(names)))
        a, b = (measures(*data[n], pick) for n in ("v1", "v2"))
        draws.append({k: b[k] - a[k] for k in a} | {f"v1 {k}": a[k] for k in a} | {f"v2 {k}": b[k] for k in b})
    ci = lambda k: [round(float(x), 3) for x in np.percentile([d[k] for d in draws], [2.5, 97.5])]
    keys = list(measures(*data["v1"], names))
    out |= {"visits": len(names), "incomplete_notes": sum(len(x[1]) for x in data["v1"][0].values()),
            "difference": {k: {"value": round(out["v2"][k] - out["v1"][k], 3), "ci": ci(k)} for k in keys},
            "intervals": {f"{v} {k}": ci(f"{v} {k}") for v in VERSIONS for k in keys}}
    (RUNS / "fresh_report.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "report"])
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    score(a.device) if a.cmd == "score" else report()
