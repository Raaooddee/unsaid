"""Score notes with both models, choose cutoffs on held-out training visits, then run the test set once.

  python scripts/evaluate.py dev  --fold 0     score the visits fold 0 never trained on
  python scripts/evaluate.py tune              pick cutoffs from all scored folds -> data/thresholds.json
  python scripts/evaluate.py test ...          OmissionBench; refuses unless the cutoffs are committed
  python scripts/evaluate.py report            metrics from the saved test scores
"""
import argparse
import json
import random
import subprocess
import time
from pathlib import Path

import torch

from scripts.train_checker import FOLDS, visits
from unsaid import checker, data
from unsaid.evidence import evidence
from unsaid.examples import context, variants
from unsaid.finder import Finder, encode
from unsaid.pipeline import missing_probability, note_score
from unsaid.scoring import bootstrap_ci, detection_at, paired_discrimination, rate
from unsaid.shipped import ShippedChecker, ShippedFinder
from unsaid.text import informative, units

ROOT = Path(__file__).resolve().parents[1]
RUNS, CUTOFFS = ROOT / "runs", ROOT / "data" / "thresholds.json"
ONNX = ROOT / "models" / "onnx"
TOP_K = 20  # only the most dangerous lines are checked, in the evaluation and in the app
FALSE_ALARM_BUDGET = 0.062  # the published method we compare against runs at 6.2%


@torch.no_grad()
def find(model, tok, us, device):
    out = model(*(x.to(device) for x in encode(tok, us))).float().sigmoid().cpu()
    lines = sorted(informative(us), key=lambda i: -float(out[i, 0]))[:TOP_K]
    return lines, [float(out[i, 0]) for i in lines], [float(out[i, 1]) for i in lines]


@torch.no_grad()
def verify(model, tok, note, lines, batch=4, keep=0):
    out = []
    for i in range(0, len(lines), batch):
        b = lines[i:i + batch]
        out += checker.log_odds(model, tok, [evidence(note, x, keep) if keep else note for x in b], b).tolist()
    return out


def score_notes(items, checker_path, finder_path, device, log, shipped=False, keep=0):
    """items: (visit key, units, note id, note). Returns one record per note."""
    ftok = checker.AutoTokenizer.from_pretrained(finder_path)
    fm = Finder.load(finder_path).to(device).eval()
    ctok, cm = checker.load(checker_path, device)
    cm.eval()
    if shipped:
        fm, cm = ShippedFinder(ONNX / "finder.int8.onnx"), ShippedChecker(ONNX / "checker.int8.onnx", cm.config)
    found, out, t = {}, [], time.time()
    for n, (key, us, nid, note) in enumerate(items, 1):
        if key not in found:
            found[key] = find(fm, ftok, us, device)
        lines, harm, noted = found[key]
        out.append({"visit": key, "note": nid, "lines": lines, "harm": harm, "noted": noted,
                    "z": verify(cm, ctok, note, [context(us, i) for i in lines], keep=keep)})
        if n % 50 == 0:
            print(f"{log} {n}/{len(items)} {(time.time() - t) / n:.2f}s per note", flush=True)
    return out, (time.time() - t) / max(len(items), 1)


def alert_score(r):
    return note_score(r["harm"], r["noted"], r["z"])


def dev(a):
    aci = sorted(visits("aci"), key=lambda v: v["id"])
    random.Random(7).shuffle(aci)
    items, truth = [], {}
    for v in (v for i, v in enumerate(aci) if i % FOLDS == a.fold):
        for k, (note, missing, _) in enumerate(variants(v, random.Random(f"dev-{v['id']}"), 6)):
            items.append((v["id"], v["units"], f"{v['id']}#{k}", note))
            truth[f"{v['id']}#{k}"] = [[f["units"][0], f["imp"]] for f in missing]
    recs, sec = score_notes(items, a.checker, a.finder, a.device, "dev", keep=a.evidence)
    for r in recs:
        r["missing"] = truth[r["note"]]
    (RUNS / f"{a.out}_fold{a.fold}.json").write_text(json.dumps(recs))
    print(f"scored {len(recs)} notes, {sec:.2f}s each")


def tune(a):
    recs = [r for f in sorted(RUNS.glob(f"{a.out}_fold*.json")) for r in json.loads(f.read_text())]
    clean, bad = [r for r in recs if not r["missing"]], [r for r in recs if r["missing"]]
    det, fa = detection_at([-alert_score(r) for r in bad], [-alert_score(r) for r in clean], FALSE_ALARM_BUDGET)
    # Alert cutoff: the highest clean-note score we are willing to alarm on, from complete notes only.
    ranked = sorted((alert_score(r) for r in clean), reverse=True)
    alert_at = ranked[int(FALSE_ALARM_BUDGET * len(ranked))] + 1e-6
    # Quiet list: anything that looks absent, kept right at least 60% of the time on held-out visits.
    # Right means removed by us, or a line the label audit says this note never mentioned.
    never = {v["id"]: {int(u) for u, p in v["recorded"].items() if p < 0.5} - {u for f in v["facts"] for u in f["units"]} for v in visits("aci")}
    pts = sorted(((missing_probability(z), i in {m[0] for m in r["missing"]} | never[r["visit"]])
                  for r in bad for i, z in zip(r["lines"], r["z"])), reverse=True)
    minor_at, hit = 0.95, 0
    for k, (s, y) in enumerate(pts, 1):
        hit += y
        if k >= 10 and hit / k >= 0.6:
            minor_at = s
    res = {"alert_at": round(alert_at, 6), "minor_at": round(minor_at, 6), "minor_right": 0.6, "top_k": TOP_K, "clean_notes": len(clean), "flawed_notes": len(bad),
           "dev_detection": round(rate(alert_score(r) >= alert_at for r in bad), 3), "dev_false_alarms": round(rate(alert_score(r) >= alert_at for r in clean), 3)}
    (ROOT / a.cutoffs).write_text(json.dumps(res | ({"evidence": a.evidence} if a.evidence else {}), indent=2) + "\n")
    print(json.dumps(res), "| ceiling", (round(det, 3), round(fa, 3)))


def committed(path):
    git = lambda *x: subprocess.run(["git", *x], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    rel = str(path.relative_to(ROOT))
    return bool(git("ls-files", rel)) and not git("status", "--porcelain", rel)


def test(a):
    if not CUTOFFS.exists() or not committed(CUTOFFS):
        raise SystemExit("commit data/thresholds.json before touching the test set")
    ps, items, seen = data.eval_pairs(), [], set()
    for p in ps:
        us = units(data.transcript(p))
        for nid, note in ((data.clean_key(p), p["clean"]), (p["pair_id"], p["errored"])):
            if nid not in seen:
                seen.add(nid)
                items.append((p["key"], us, nid, note))
    recs, sec = score_notes(items, a.checker, a.finder, "cpu", "test", shipped=True)
    (RUNS / "test_scores.json").write_text(json.dumps({"seconds_per_note": sec, "device": "cpu, 8-bit weights", "records": recs}))
    report(a)


def report(a):
    doc, cut = json.loads((RUNS / "test_scores.json").read_text()), json.loads(CUTOFFS.read_text())
    s = {r["note"]: alert_score(r) for r in doc["records"]}
    ps = data.eval_pairs()
    flag = lambda k: s[k] >= cut["alert_at"]
    clean = {data.clean_key(p): p["key"] for p in ps}
    omit = [p for p in ps if p["type"] == "omit"]
    ci = lambda xs, f, g: [round(x, 3) for x in bootstrap_ci(xs, g, lambda ys: rate(map(f, ys)))]
    det = lambda xs: {"n": len(xs), "caught": round(rate(flag(p["pair_id"]) for p in xs), 3), "ci": ci(xs, lambda p: flag(p["pair_id"]), lambda p: p["key"])}
    out = {
        "omissions": det(omit),
        # An alert only counts as caused by the omission if the complete version of the same note was quiet.
        "also_flagged_when_complete": sum(flag(p["pair_id"]) and flag(data.clean_key(p)) for p in omit),
        "flagged": sum(flag(p["pair_id"]) for p in omit),
        "false_alarms": {"n": len(clean), "rate": round(rate(map(flag, clean)), 3), "ci": ci(list(clean), flag, lambda k: clean[k])},
        "by_severity": {k: det([p for p in omit if p["severity"] == k]) for k in ("critical", "supporting", "peripheral")},
        "by_trace": {k: det([p for p in omit if p["residual_level"] == k]) for k in ("complete", "partial-weak", "partial-strong")},
        "by_source": {k: det([p for p in omit if p["stratum"] == k]) for k in ("aci", "primock", "authored", "trapblind")},
        "paired": {k: round(paired_discrimination((-s[p["pair_id"]], -s[data.clean_key(p)]) for p in ps if (p["type"] == "omit") == o), 3)
                   for k, o in (("omissions", True), ("commissions", False))},
        "ceiling_at_6.2": [round(x, 3) for x in detection_at([-s[p["pair_id"]] for p in omit], [-s[k] for k in clean], 0.0625)],
        "seconds_per_note": round(doc["seconds_per_note"], 2), "device": doc["device"],
    }
    (RUNS / "test_report.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dev", "tune", "test", "report"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--checker")
    ap.add_argument("--finder")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--evidence", type=int, default=0, help="dev and tune: note sentences shown per line, 0 for the whole note")
    ap.add_argument("--out", default="dev", help="dev and tune: name of the saved scores")
    ap.add_argument("--cutoffs", default="data/thresholds.json", help="tune only: where to write the cutoffs")
    a = ap.parse_args()
    {"dev": dev, "tune": tune, "test": test, "report": report}[a.cmd](a)
