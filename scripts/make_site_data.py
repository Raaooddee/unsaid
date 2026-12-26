"""Write the numbers and sample findings the site shows. Both come from real model output, never by hand."""
import json

from scripts.evaluate import CUTOFFS, ONNX, ROOT, score_notes
from unsaid.pipeline import rank
from unsaid.text import units

WEB = ROOT / "web" / "src"


def main():
    samples = json.loads((ROOT / "data/samples.json").read_text())
    cut = json.loads(CUTOFFS.read_text())
    recs, _ = score_notes([(s["id"], units(s["transcript"]), s["id"], s["note"]) for s in samples],
                          ROOT / "models/checker", ROOT / "models/finder", "cpu", "samples", shipped=True)
    out = {}
    for s, r in zip(samples, recs):
        found = rank(units(s["transcript"]), r["lines"], r["harm"], r["noted"], r["z"], cut["alert_at"], cut["minor_at"])
        out[s["id"]] = {"omissions": [{"line": o.line, "harm": o.harm, "missing": o.missing, "tier": o.tier} for o in found],
                        "lines_checked": len(r["lines"])}
        print(s["id"], [(o.tier, o.text[:70]) for o in found])
    (WEB / "sample-results.json").write_text(json.dumps(out, indent=1) + "\n")
    report = json.loads((ROOT / "runs/test_report.json").read_text())
    report["download_mb"] = round(sum(f.stat().st_size for f in ONNX.glob("*.int8.onnx")) / 1e6)
    (WEB / "report.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
