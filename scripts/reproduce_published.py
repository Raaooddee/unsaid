"""Check our scorer against the benchmark authors' published numbers, from their raw judge records."""
import json
from collections import defaultdict

from unsaid.data import BENCH, clean_key, eval_pairs
from unsaid.scoring import paired_discrimination, rate

pairs = {p["pair_id"]: p for p in eval_pairs()}
cells = defaultdict(dict)
for f in (BENCH / "judgements/judges/w2-ablation").glob("*/w2_grid_gpt54.json"):
    doc = json.loads(f.read_text())
    if doc.get("tag") and len(doc["records"]) < 200:
        continue
    for r in doc["records"]:
        if r.get("dataset_version") == "factorial-v1":
            cells[r["cell"], r["replicate"]][r["pair_id"] or r["clean_key"]] = r

out = defaultdict(list)
for (cell, rep), rec in cells.items():
    if not all(pid in rec and clean_key(p) in rec for pid, p in pairs.items()):
        continue
    score = lambda om: paired_discrimination(
        (rec[i]["aggregate"], rec[clean_key(p)]["aggregate"])
        for i, p in pairs.items() if (p["type"] == "omit") == om)
    out[cell].append((score(True), score(False),
                      rate(rec[i]["flagged"] for i, p in pairs.items() if p["type"] == "omit"),
                      rate(rec[k]["flagged"] for k in {clean_key(p) for p in pairs.values()})))
print(f"{'design':12} reps  omit  commit  detect  false-alarm")
for cell, v in sorted(out.items()):
    print(f"{cell:12} {len(v):4}", *(f"{sum(x) / len(v):6.3f}" for x in zip(*v)))
