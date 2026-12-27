"""Export a model for the browser: ONNX graph, int8 weights, checked against PyTorch."""
import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

from unsaid import checker, finder

ROOT = Path(__file__).resolve().parents[1]


class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["checker", "finder"])
    ap.add_argument("--path", required=True, help="model folder, or 'base' for the untrained one")
    a = ap.parse_args()
    out = ROOT / "models" / "onnx"
    out.mkdir(parents=True, exist_ok=True)
    seq = torch.export.Dim("seq", min=8, max=8192)
    batch = torch.export.Dim("batch", min=1, max=64)
    ids, mask = torch.randint(100, 5000, (2, 60)), torch.ones(2, 60, dtype=torch.long)
    if a.kind == "checker":
        tok, m = checker.load(*([] if a.path == "base" else [a.path]))
        model, args = Logits(m), (ids, mask)
        shapes = {"input_ids": {0: batch, 1: seq}, "attention_mask": {0: batch, 1: seq}}
    else:
        model = finder.Finder() if a.path == "base" else finder.Finder.load(a.path)
        lines = torch.export.Dim("lines", min=1, max=2000)
        args = (ids[:1], mask[:1], torch.rand(5, 60) > 0.5)
        shapes = {"input_ids": {1: seq}, "attention_mask": {1: seq}, "line_mask": {0: lines, 1: seq}}
    model.eval()
    full, small = out / f"{a.kind}.onnx", out / f"{a.kind}.int8.onnx"
    torch.onnx.export(model, args, full, dynamo=True, dynamic_shapes=shapes, input_names=list(shapes), output_names=["logits"], external_data=False)
    # Only the stored weights are 8-bit; the arithmetic stays in float. Full int8 arithmetic gave different answers
    # in the browser than in Python (log-odds off by 1.6 on average), and this gives the same answer in both.
    quantize_dynamic(full, small, weight_type=QuantType.QInt8, op_types_to_quantize=["Gather"])
    q = MatMulNBitsQuantizer(onnx.load(small), bits=8, block_size=32, is_symmetric=True, accuracy_level=1)
    q.process()
    q.model.save_model_to_file(str(small))

    # A different length from the one exported, so a graph that froze its shapes fails here.
    ids2, mask2 = torch.randint(100, 5000, args[0].shape[:1] + (333,)), torch.ones(args[0].shape[0], 333, dtype=torch.long)
    args2 = (ids2, mask2) if a.kind == "checker" else (ids2, mask2, torch.rand(9, 333) > 0.5)
    with torch.no_grad():
        want = model(*args2).numpy()
    for f in (full, small):
        got = ort.InferenceSession(f).run(None, dict(zip(shapes, (x.numpy() for x in args2))))[0]
        print(f.name, f"{f.stat().st_size / 1e6:.0f} MB, largest difference from PyTorch {np.abs(got - want).max():.4f}")


if __name__ == "__main__":
    main()
