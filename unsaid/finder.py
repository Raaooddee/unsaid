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
    """Tokenise line by line, so each token's line is known and the browser can do exactly the same."""
    ids, owner = [tok.cls_token_id], [-1]
    for i, u in enumerate(us):
        piece = tok(f"{u['speaker']}: {u['text']}\n", add_special_tokens=False)["input_ids"]
        ids += piece
        owner += [i] * len(piece)
    ids.append(tok.sep_token_id)
    owner.append(-1)
    if len(ids) > MAX_TOKENS:
        raise ValueError(f"visit exceeds {MAX_TOKENS} tokens")
    owner = torch.tensor(owner)
    return torch.tensor([ids]), torch.ones(1, len(ids), dtype=torch.long), owner[None] == torch.arange(len(us))[:, None]
