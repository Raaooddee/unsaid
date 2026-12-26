"""Feasibility only: GIVEN the right fact, can an untrained small NLI model see that it is gone?"""
import time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from unsaid.data import eval_pairs
from unsaid.scoring import paired_discrimination, detection_at

name = "tasksource/ModernBERT-base-nli"
tok = AutoTokenizer.from_pretrained(name)
m = AutoModelForSequenceClassification.from_pretrained(name).to("mps").eval()
ent = next(i for i, l in m.config.id2label.items() if l.lower().startswith("entail"))
ps = [p for p in eval_pairs() if p["type"] == "omit" and (p["target"] or {}).get("kind") == "must_contain"]
items = [(p[k], p["target"]["fact"]) for p in ps for k in ("errored", "clean")]
t = time.time(); s = []
with torch.no_grad():
    for i in range(0, len(items), 8):
        b = tok(*map(list, zip(*items[i:i + 8])), truncation="only_first", max_length=2048, padding=True, return_tensors="pt").to("mps")
        s += m(**b).logits.softmax(-1)[:, ent].tolist()
pr = list(zip(s[::2], s[1::2]))
print(f"{len(ps)} omission pairs, {(time.time() - t) / len(items) * 1000:.0f} ms per check")
for lvl in (None, "complete", "partial-weak", "partial-strong"):
    x = [q for q, p in zip(pr, ps) if lvl in (None, p["residual_level"])]
    if x: print(lvl or "all", len(x), "paired", round(paired_discrimination(x), 3), "ceiling detect@6% fa", detection_at([a for a, _ in x], [b for _, b in x], 0.0625))
