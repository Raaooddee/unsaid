"""Fine-tune the Checker. Folds split by visit; the held-out fold is only ever scored, never trained on."""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from unsaid.checker import load, log_odds
from unsaid.evidence import evidence
from unsaid.examples import checker_examples, paired_examples, usable

ROOT = Path(__file__).resolve().parents[1]
FOLDS = 5
MICRO = 2  # notes per forward pass; gradients add up to the full batch, so a 16 GB Mac can train on long notes


def visits(source):
    path = ROOT / "data/raw/labels" / f"{source}.audited.jsonl"
    return [v for v in map(json.loads, path.open()) if usable(v)] if path.exists() else []


def batches(ex, size, rng):
    """Similar lengths together to waste less padding, then shuffled."""
    ex = sorted(ex, key=lambda e: len(e["note"]) + rng.random() * 400)
    out = [ex[i:i + size] for i in range(0, len(ex), size)]
    rng.shuffle(out)
    return out


@torch.no_grad()
def score(model, tok, ex, size=8):
    model.eval()
    order = sorted(range(len(ex)), key=lambda i: len(ex[i]["note"]))
    out = [0.0] * len(ex)
    for i in range(0, len(order), size):
        ix = order[i:i + size]
        for j, s in zip(ix, log_odds(model, tok, [ex[k]["note"] for k in ix], [ex[k]["line"] for k in ix]).tolist()):
            out[j] = s
    return out


def drop_doubtful(model, tok, ex, limit=2.0):
    """Remove 'missing' examples that the untrained model is confident are still in the note.

    Usually the fact is restated in a sentence the labeller did not link. Used on training examples only,
    so the held-out numbers keep their noise and are not flattered.
    """
    gone = [e for e in ex if not e["recorded"]]
    bad = {id(e) for e, z in zip(gone, score(model, tok, gone)) if z > limit}
    print(f"dropped {len(bad)} of {len(gone)} 'missing' examples as doubtful", flush=True)
    return [e for e in ex if id(e) not in bad]


def auc(scores, labels):
    """Chance that a recorded line outscores a missing one."""
    pos, neg = [s for s, y in zip(scores, labels) if y], [s for s, y in zip(scores, labels) if not y]
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / max(len(pos) * len(neg), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, help="visits to hold out; -1 trains the final model on everything")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--max-steps", type=int, default=10**9)
    ap.add_argument("--max-dev", type=int, default=10**9)
    ap.add_argument("--evidence", type=int, default=0, help="show the Checker only this many note sentences per line; 0 shows the whole note")
    ap.add_argument("--pairs", action="store_true", help="also show every removed line against the complete note")
    ap.add_argument("--out", default="checker", help="folder name under models/")
    a = ap.parse_args()
    torch.manual_seed(0)
    rng = random.Random(0)
    aci = sorted(visits("aci"), key=lambda v: v["id"])
    random.Random(7).shuffle(aci)
    # The final model has nothing held out; it still reports on fold 0, which it has seen, as a sanity check only.
    dev_v = [v for i, v in enumerate(aci) if i % FOLDS == max(a.fold, 0)]
    train_v = [v for i, v in enumerate(aci) if i % FOLDS != a.fold]
    train = [e for v in train_v for e in checker_examples(v, n=14, recorded_per_note=1 if a.pairs else 2)]
    train += [e for v in visits("syn") for e in checker_examples(v, n=8, recorded_per_note=1 if a.pairs else 2)]
    if a.pairs:  # the missing half is already in train, so only the complete-note half is new
        train += [e for v, n in [(v, 14) for v in train_v] + [(v, 8) for v in visits("syn")] for e in paired_examples(v, n=n) if e["recorded"]]
    dev = [e for v in dev_v for e in checker_examples(v, n=8, recorded_per_note=3)][: a.max_dev]
    if not train or not dev:
        raise SystemExit("no labelled visits for this fold; run scripts/label_teacher.py first")
    if a.evidence:
        for e in train + dev:
            e["note"] = evidence(e["note"], e["line"], a.evidence)
    y = [e["recorded"] for e in dev]
    tok, model = load(device=a.device)
    train = drop_doubtful(model, tok, train)
    # Missing lines are rarer than recorded ones; weight them up so both kinds of mistake cost the same.
    pos = sum(e["recorded"] for e in train)
    weight = torch.tensor([pos / max(len(train) - pos, 1), 1.0], device=a.device)
    print(f"train {len(train)} ({pos} recorded) from {len(train_v)}+ visits, dev {len(dev)} from {len(dev_v)}", flush=True)
    print(f"untrained dev AUC {auc(score(model, tok, dev), y):.3f}", flush=True)
    if a.device == "mps":
        torch.mps.empty_cache()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    total = min(a.max_steps, a.epochs * math.ceil(len(train) / a.batch))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / max(0.1 * total, 1), max(0.0, (total - s) / (0.9 * total))))
    step, t = 0, time.time()
    for ep in range(a.epochs):
        model.train()
        for b in batches(train, a.batch, rng):
            if step >= total:
                break
            loss = 0.0
            for m in (b[i:i + MICRO] for i in range(0, len(b), MICRO)):
                t_y = torch.tensor([e["recorded"] for e in m], device=a.device)
                z = log_odds(model, tok, [e["note"] for e in m], [e["line"] for e in m])
                part = F.binary_cross_entropy_with_logits(z, t_y.float(), weight=weight[t_y], reduction="sum") / len(b)
                part.backward()
                loss += part.item()
            if not math.isfinite(loss):
                raise RuntimeError(f"loss became {loss} at step {step}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(), sched.step(), opt.zero_grad()
            step += 1
            if step % 20 == 0 and a.device == "mps":
                torch.mps.empty_cache()  # every new padded length leaves buffers behind
            if step % 50 == 0 or step == total:
                print(f"step {step}/{total} loss {loss:.3f} {(time.time() - t) / step:.2f}s/step", flush=True)
        s = score(model, tok, dev)
        print(f"epoch {ep + 1} dev AUC {auc(s, y):.3f}", flush=True)
    out = ROOT / "models" / (a.out if a.fold < 0 else f"{a.out}-fold{a.fold}")
    model.save_pretrained(out), tok.save_pretrained(out)
    (out / "dev_scores.json").write_text(json.dumps([{"visit": e["visit"], "recorded": e["recorded"], "score": x} for e, x in zip(dev, s)]))


if __name__ == "__main__":
    main()
