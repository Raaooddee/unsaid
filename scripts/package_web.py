"""Copy the exported models into the site as content-named chunks small enough for static hosting."""
import hashlib
import json
from pathlib import Path

from unsaid import checker

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web" / "public" / "models"
CHUNK = 40_000_000


def main():
    cut = json.loads((ROOT / "data/thresholds.json").read_text())
    tok = checker.AutoTokenizer.from_pretrained(ROOT / "models/checker")
    cfg = json.loads((ROOT / "models/checker/config.json").read_text())
    entail = next(int(i) for i, x in cfg["id2label"].items() if x.lower().startswith("entail"))
    cut |= {"entail": entail, "cls": tok.cls_token_id, "sep": tok.sep_token_id, "pad": tok.pad_token_id}
    src = {
        "tokenizer.json": (ROOT / "models/checker/tokenizer.json").read_bytes(),
        "tokenizer_config.json": (ROOT / "models/checker/tokenizer_config.json").read_bytes(),
        "cutoffs.json": json.dumps(cut).encode(),
        "finder.onnx": (ROOT / "models/onnx/finder.int8.onnx").read_bytes(),
        "checker.onnx": (ROOT / "models/onnx/checker.int8.onnx").read_bytes(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    keep, files = set(), {}
    for name, blob in src.items():
        files[name] = []
        for i in range(0, len(blob), CHUNK):
            part = blob[i:i + CHUNK]
            f = f"{hashlib.sha256(part).hexdigest()[:16]}.bin"
            (OUT / f).write_bytes(part)
            files[name].append(f)
            keep.add(f)
    for old in OUT.glob("*.bin"):
        if old.name not in keep:
            old.unlink()
    version = hashlib.sha256(json.dumps(files).encode()).hexdigest()[:12]
    (OUT / "manifest.json").write_text(json.dumps({"version": version, "total": sum(map(len, src.values())), "files": files}))
    print(version, f"{sum(map(len, src.values())) / 1e6:.0f} MB in {len(keep)} chunks")


if __name__ == "__main__":
    main()
