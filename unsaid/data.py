"""Load OmissionBench. The benchmark is for evaluation only: never train or tune on it."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data" / "raw" / "omissionbench"


def clean_key(pair):
    return f"{pair['key']}|clean|{hashlib.sha256(pair['clean'].encode()).hexdigest()[:12]}"


def eval_pairs():
    doc = json.loads((BENCH / "pairs" / "dataset_v2.json").read_text())
    return [p for p in doc["pairs"] if p["eval_set"]]


def transcript(pair):
    return (BENCH / "transcripts" / pair["stratum"] / f"{pair['id']}.txt").read_text()
