"""Label training visits with a local open model (Qwen3.5-9B, Apache 2.0). Resumable, one JSON line per visit.

Reads only the ACI-Bench train split and MTS-Dialog. OmissionBench is never opened here.
"""
import argparse
import csv
import json
import re
import time
from pathlib import Path

from unsaid.text import note_spans, units

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "labels"
PROMPT = """You are auditing a medical note against the visit it came from.

TRANSCRIPT (numbered lines)
{t}

NOTE (numbered sentences)
{n}

List the distinct clinical facts the TRANSCRIPT establishes that a complete note should record: symptoms and their timing, relevant negatives, history, medicines and doses, allergies, social and family history, exam findings, results, diagnoses, plans, safety advice. Skip small talk. One fact per row, at most {k} rows, most important first.

Row format, four fields separated by |
importance | transcript lines | note sentences | fact

importance: C if leaving it out could change diagnosis, treatment or safety; S if useful but unlikely to change care; P if minor.
transcript lines: the line numbers that state the fact, e.g. 12,13
note sentences: EVERY note sentence number that states or implies the fact, or 0 if the note does not record it.
fact: one short sentence.

Output only the rows."""
ROW = re.compile(r"^\s*([CSP])\s*\|\s*([\d,\s-]+)\|\s*([\d,\s-]+)\|\s*(.+?)\s*$")


def numbers(s):
    out = set()
    for a, b in re.findall(r"(\d+)(?:\s*-\s*(\d+))?", s):
        out |= set(range(int(a), min(int(b or a), int(a) + 8) + 1))
    return sorted(out)


def parse(text, n_units, n_sents):
    """Keep only rows whose line numbers really exist; the model's word is not trusted."""
    facts, bad = [], 0
    for line in filter(str.strip, text.splitlines()):
        m = ROW.match(line)
        ev, ns = (numbers(m[2]), numbers(m[3])) if m else ([], [])
        if not m or not ev or not ns or ev[0] < 1 or ev[-1] > n_units or ns[-1] > n_sents:
            bad += 1
            continue
        facts.append({"imp": m[1], "units": [i - 1 for i in ev], "sents": [i - 1 for i in ns if i], "fact": m[4]})
    return facts, bad


def visits():
    csv.field_size_limit(10**9)
    for r in csv.DictReader(open(ROOT / "data/raw/aci/train.csv")):
        yield f"aci-{r['encounter_id']}", r["dialogue"], r["note"]
    for r in csv.DictReader(open(ROOT / "data/raw/mts/TrainingSet.csv")):
        if len(r["dialogue"].split()) >= 80 and len(r["section_text"].split()) >= 30:
            yield f"mts-{r['ID']}", r["dialogue"], r["section_text"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["aci", "mts"], required=True)
    ap.add_argument("--limit", type=int, default=10**9)
    ap.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    a = ap.parse_args()
    from mlx_lm import generate, load
    model, tok = load(a.model)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{a.source}.jsonl"
    done = {json.loads(x)["id"] for x in path.open()} if path.exists() else set()
    todo = [v for v in visits() if v[0].startswith(a.source) and v[0] not in done][: a.limit]
    for vid, dialogue, note in todo:
        us, sp = units(dialogue), note_spans(note)
        prompt = PROMPT.format(
            t="\n".join(f"{i}. {u['speaker']}: {u['text']}" for i, u in enumerate(us, 1)),
            n="\n".join(f"{i}. {note[x:y]}" for i, (x, y) in enumerate(sp, 1)),
            k=40 if a.source == "aci" else 15)
        msg = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=False)
        t = time.time()
        raw = generate(model, tok, msg, max_tokens=2600 if a.source == "aci" else 900)
        facts, bad = parse(raw, len(us), len(sp))
        with path.open("a") as f:
            f.write(json.dumps({"id": vid, "note": note, "units": us, "facts": facts, "bad_rows": bad, "raw": raw}) + "\n")
        print(vid, f"{time.time() - t:.0f}s units={len(us)} sents={len(sp)} facts={len(facts)} bad={bad}", flush=True)


if __name__ == "__main__":
    main()
