"""Checker: does this note record what was said on this transcript line?

A natural language inference model already knows 'does text A support statement B', so training starts from
that head instead of a blank one. Score = log-odds of 'entailment' against everything else.
"""
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE = "tasksource/ModernBERT-base-nli"
REVISION = "de4ab7e77845098b7fab7f6ab9d370ddff27b19c"
MAX_TOKENS = 2048


def load(path=BASE, device="cpu"):
    rev = {"revision": REVISION} if path == BASE else {}
    tok = AutoTokenizer.from_pretrained(path, **rev)
    model = AutoModelForSequenceClassification.from_pretrained(path, **rev).to(device)
    return tok, model


def log_odds(model, tok, notes, lines):
    """Positive means recorded. A note over the limit raises, because silently cut text would look like an omission."""
    batch = tok(notes, lines, padding=True, return_tensors="pt")
    if batch["input_ids"].shape[1] > MAX_TOKENS:
        raise ValueError(f"note and line exceed {MAX_TOKENS} tokens")
    logits = model(**batch.to(model.device)).logits.float()
    ent = next(i for i, x in model.config.id2label.items() if x.lower().startswith("entail"))
    rest = [i for i in range(logits.shape[1]) if i != ent]
    return logits[:, ent] - logits[:, rest].logsumexp(1)
