"""Run the exported int8 models from Python, so the reported results come from the files visitors download."""
from types import SimpleNamespace

import onnxruntime as ort
import torch


class Shipped:
    """Stands in for either PyTorch model: same inputs, same output shape, CPU only."""

    device = torch.device("cpu")

    def __init__(self, path, config=None):
        self.session, self.config = ort.InferenceSession(str(path)), config

    def _run(self, **x):
        return torch.from_numpy(self.session.run(None, {k: v.numpy() for k, v in x.items()})[0])


class ShippedChecker(Shipped):
    def __call__(self, input_ids, attention_mask, **_):
        return SimpleNamespace(logits=self._run(input_ids=input_ids, attention_mask=attention_mask))


class ShippedFinder(Shipped):
    def __call__(self, input_ids, attention_mask, line_mask):
        return self._run(input_ids=input_ids, attention_mask=attention_mask, line_mask=line_mask)
