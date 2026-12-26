"""Finder: which transcript lines would be dangerous to leave out of the note?

Reads the whole visit once, so a line is judged in context, and gives each line two scores:
harm (0-1, how dangerous leaving it out would be) and noted (0-1, would a clinician normally record it).
"""
import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

BASE = "answerdotai/ModernBERT-base"
MAX_TOKENS = 8192


def layout(us):
    """The visit as one string, plus the character range of each line in it."""
    text, spans = "", []
    for u in us:
        start = len(text)
        text += f"{u['speaker']}: {u['text']}\n"
        spans.append((start, len(text) - 1))
    return text, spans


class Finder(torch.nn.Module):
    def __init__(self, base=BASE):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base)
        self.head = torch.nn.Linear(self.encoder.config.hidden_size, 2)

    def forward(self, input_ids, attention_mask, line_mask):
        """line_mask is lines x tokens; each line is the mean of its own tokens."""
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[0]
        m = line_mask.to(h.dtype)
        return self.head(m @ h / m.sum(1, keepdim=True).clamp(min=1))

    def save(self, path, tok):
        self.encoder.save_pretrained(path)
        tok.save_pretrained(path)
        torch.save(self.head.state_dict(), Path(path) / "head.pt")

    @classmethod
    def load(cls, path):
        model = cls(path)
        model.head.load_state_dict(torch.load(Path(path) / "head.pt", weights_only=True, map_location="cpu"))
        return model.eval()


def encode(tok, us):
    text, spans = layout(us)
    enc = tok(text, return_offsets_mapping=True, return_tensors="pt")
    if enc["input_ids"].shape[1] > MAX_TOKENS:
        raise ValueError(f"visit exceeds {MAX_TOKENS} tokens")
    off = enc.pop("offset_mapping")[0]
    # Special tokens have an empty range and belong to no line.
    mask = torch.stack([(off[:, 0] < b) & (off[:, 1] > a) & (off[:, 1] > off[:, 0]) for a, b in spans])
    return enc["input_ids"], enc["attention_mask"], mask
