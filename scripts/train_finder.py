"""Train the Finder on per-line harm scores. Same visit-level folds as the Checker."""
import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from scripts.train_checker import FOLDS, auc, visits
from unsaid.finder import BASE, Finder, encode

ROOT = Path(__file__).resolve().parents[1]


def targets(v):
    """(line indexes, harm 0-1, recorded by the clinician 0/1) for lines that can carry a fact."""
    noted = {f["units"][0] for f in v["facts"] if f["sents"]}
    ix = sorted(map(int, v["harm"]))
    return ix, [v["harm"][str(i)] / 9 for i in ix], [float(i in noted) for i in ix]


@torch.no_grad()
def predict(model, tok, v, device):
    model.eval()
    ix, harm, noted = targets(v)
    out = model(*(x.to(device) for x in encode(tok, v["units"])))[ix].float().sigmoid().cpu()
    return ix, harm, noted, out[:, 0].tolist(), out[:, 1].tolist()


def evaluate(model, tok, vs, device):
    h, n, ph, pn = [], [], [], []
    for v in vs:
        _, a, b, c, d = predict(model, tok, v, device)
        h += a; n += b; ph += c; pn += d
    return {"critical_auc": round(auc(ph, [x >= 5.5 / 9 for x in h]), 3), "noted_auc": round(auc(pn, n), 3),
            "harm_mae_0to9": round(9 * sum(abs(a - b) for a, b in zip(h, ph)) / len(h), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    torch.manual_seed(0)
    rng = random.Random(0)
    aci = sorted(visits("aci"), key=lambda v: v["id"])
    random.Random(7).shuffle(aci)
    dev = [v for i, v in enumerate(aci) if i % FOLDS == max(a.fold, 0)]  # seen in training when fold is -1
    train = [v for i, v in enumerate(aci) if i % FOLDS != a.fold] + visits("syn")
    if not dev or len(train) < 2:
        raise SystemExit("no labelled visits for this fold; run scripts/label_teacher.py first")
    tok, model = AutoTokenizer.from_pretrained(BASE), Finder().to(a.device)
    model.encoder.gradient_checkpointing_enable()  # whole visits do not fit in 16 GB otherwise
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    accum, total = 4, a.epochs * (len(train) // 4 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (0.1 * total), max(0.0, (total - s) / (0.9 * total))))
    t = time.time()
    for ep in range(a.epochs):
        model.train()
        rng.shuffle(train)
        for i, v in enumerate(train, 1):
            ix, harm, noted = targets(v)
            out = model(*(x.to(a.device) for x in encode(tok, v["units"])))[ix].float()
            loss = F.binary_cross_entropy_with_logits(out, torch.tensor([harm, noted], device=a.device).T)
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss became {loss.item()} on {v['id']}")
            (loss / accum).backward()
            if a.device == "mps":
                torch.mps.empty_cache()
            if i % accum == 0 or i == len(train):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(), sched.step(), opt.zero_grad()
        print(f"epoch {ep + 1} {time.time() - t:.0f}s dev {evaluate(model, tok, dev, a.device)}", flush=True)
    out = ROOT / "models" / ("finder" if a.fold < 0 else f"finder-fold{a.fold}")
    model.save(out, tok)
    (out / "dev_preds.json").write_text(json.dumps({v["id"]: dict(zip(("lines", "harm", "noted", "p_harm", "p_noted"), predict(model, tok, v, a.device))) for v in dev}))


if __name__ == "__main__":
    main()
