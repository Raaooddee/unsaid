"""Label training visits with a local open model (Qwen3.5-9B, Apache 2.0). Resumable, one JSON line per visit.

Reads only the ACI-Bench train split and the fictional visits from make_visits.py. OmissionBench is never opened here.
"""
import argparse
import csv
import json
import re
import time
from pathlib import Path

from unsaid.text import informative, is_heading, is_question, note_spans, units

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "labels"
ALIGN = """Below are a doctor visit and the note written about it.

VISIT
{t}

NOTE
{n}

For each NOTE sentence, give the VISIT lines where that information was actually said. Compare the meaning, not the position: N4 usually does not match T4. When the information is in a patient's answer, give the answer line. Use "none" for headings or anything not said in the visit.

Write one row per note sentence, in order, like this:
N1: none
N2: T31
N3: T8, T10

Rows:"""
HARM = """Below is a doctor visit.

VISIT
{t}

A medical note was written about this visit. I will name one line, and you say how much harm could follow if the note left out what that line says.
0 = none: small talk, acknowledgement, instructions to a computer.
3 = little: routine detail, a routine negative, a normal finding.
6 = moderate: relevant history or symptom that a later clinician would want.
9 = severe: it could change the diagnosis, delay urgent action or make treatment unsafe, such as a drug allergy, a new or changed medicine, not taking a prescribed medicine, an alarming symptom, or a key abnormal finding.

"""
HARM_Q = """Line T{i}: {x}
Harm if left out, 0 to 9. Answer with one digit."""
CRITICAL = 5.5  # expected harm at or above this is a critical line
MAX_SHARE = 0.3  # and never more than this share of a visit


STATE = """Below is a doctor visit.

VISIT
{t}

Rewrite what is said in each of these lines as one short sentence for a medical note, using only what the visit says: {ids}

One row per line, like this:
T7: The patient denies fever.

Rows:"""


def rows(text, prefix, n):
    """{index: value} for rows whose id exists. Repeated or invented ids are ignored."""
    out = {}
    for m in re.finditer(rf"^\W*{prefix}(\d+)\s*:\s*(.+?)\s*$", text, re.M):
        i = int(m[1]) - 1
        if 0 <= i < n and i not in out:
            out[i] = m[2]
    return out


def ids(text, prefix, n):
    """Distinct zero-based ids in the order the model gave them; ids that do not exist are dropped."""
    return list(dict.fromkeys(int(i) - 1 for i in re.findall(rf"{prefix}(\d+)", text) if 1 <= int(i) <= n))


MAX_LINKS = 10  # a sentence tied to more lines than this is a vague summary, not a record of any one of them


def critical_lines(harm, n):
    """Lines with high expected harm, worst first, capped so 'critical' keeps its meaning."""
    top = sorted((i for i, h in harm.items() if h >= CRITICAL), key=lambda i: -harm[i])
    return top[: max(1, round(MAX_SHARE * n))]


def combine(align, critical, state, us, keep, sentences):
    """One entry per line worth recording, with the note sentences that record it."""
    sents = {}
    for s, v in rows(align, "N", len(sentences)).items():
        lines = [i for i in ids(v, "T", len(us)) if i in keep]
        if len(lines) <= MAX_LINKS and not is_heading(sentences[s]):
            for i in lines:
                sents.setdefault(i, []).append(s)
    said = rows(state, "T", len(us))
    return [{"imp": "C" if u in critical else "S", "units": [u], "sents": sents.get(u, []), "fact": said.get(u, "")}
            for u in keep if u in sents or (u in critical and u in said)], sents


def choice_probs(model, tok, prefix, questions, choices):
    """{key: probability of each allowed answer}, read from the model's next-token scores.

    The shared prefix is processed once and its cache reused, so each question costs only its own few tokens.
    """
    import copy

    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    def chat(q):
        return tok.apply_chat_template([{"role": "user", "content": prefix + q}], add_generation_prompt=True, enable_thinking=False)

    full = {k: chat(q) for k, q in questions.items()}
    first = next(iter(full.values()))
    shared = min((next((k for k, (a, b) in enumerate(zip(first, f)) if a != b), len(first) - 1) for f in full.values()), default=0)
    shared = min(shared, *(len(f) - 1 for f in full.values()))
    cache = make_prompt_cache(model)
    for s in range(0, shared, 512):
        model(mx.array(first[s:min(s + 512, shared)])[None], cache=cache)
        mx.eval([c.state for c in cache])
    allowed = mx.array([tok.encode(c, add_special_tokens=False)[-1] for c in choices])
    out = {}
    for k, f in full.items():
        logits = model(mx.array(f[shared:])[None], cache=copy.deepcopy(cache))[0, -1, allowed]
        out[k] = mx.softmax(logits.astype(mx.float32)).tolist()
    return out


def harm_scores(model, tok, prefix, lines):
    """Expected 0-9 harm per line."""
    probs = choice_probs(model, tok, prefix, {i: HARM_Q.format(i=i + 1, x=x) for i, x in lines.items()}, "0123456789")
    return {i: round(sum(d * q for d, q in enumerate(p)), 2) for i, p in probs.items()}


def spoken(us, i):
    """The line in quotes, with the question it answers: 'yes, I am' means nothing alone."""
    line = f'"{us[i]["text"]}"'
    if i and is_question(us[i - 1]["text"]) and us[i - 1]["speaker"] != us[i]["speaker"]:
        return f'{line} (answering "{us[i - 1]["text"]}")'
    return line


def visits():
    csv.field_size_limit(10**9)
    for r in csv.DictReader(open(ROOT / "data/raw/aci/train.csv")):
        yield f"aci-{r['encounter_id']}", r["dialogue"], r["note"]
    # Locked test visits for comparing versions. Labelled the same way, never trained on.
    fresh = set(json.loads((ROOT / "data/fresh_visits.json").read_text())["visits"])
    for p in sorted((ROOT / "data/raw/aci").glob("*.csv")):
        for r in csv.DictReader(open(p)):
            if r["encounter_id"] in fresh:
                yield f"fresh-{r['encounter_id']}", r["dialogue"], r["note"]
    made = ROOT / "data/raw/synthetic/visits.jsonl"
    for v in map(json.loads, made.open() if made.exists() else []):
        yield v["id"], v["dialogue"], v["note"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["aci", "syn", "fresh"], required=True)
    ap.add_argument("--limit", type=int, default=10**9)
    ap.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    a = ap.parse_args()
    from mlx_lm import generate, load
    import mlx.core as mx
    mx.set_cache_limit(512 * 2**20)  # hand memory back between visits; long ones ran a 16 GB Mac out of it
    model, tok = load(a.model)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{a.source}.jsonl"
    done = {json.loads(x)["id"] for x in path.open()} if path.exists() else set()
    todo = [v for v in visits() if v[0].startswith(a.source) and v[0] not in done][: a.limit]
    for vid, dialogue, note in todo:
        us, sp = units(dialogue), note_spans(note)
        keep = informative(us)
        sentences = [note[x:y] for x, y in sp]
        t = "\n".join((f"T{i + 1}. " if i in keep else "   ") + f"{u['speaker']}: {u['text']}" for i, u in enumerate(us))
        n = "\n".join(f"N{i}. {x}" for i, x in enumerate(sentences, 1) if not is_heading(x))
        real = sum(not is_heading(x) for x in sentences)

        def ask(prompt, budget):
            msg = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=False)
            return generate(model, tok, msg, max_tokens=budget)

        t0 = time.time()
        align = ask(ALIGN.format(t=t, n=n), 60 + 48 * len(sp))
        harm = harm_scores(model, tok, HARM.format(t=t), {i: spoken(us, i) for i in keep})
        critical = critical_lines(harm, len(keep))
        _, sents = combine(align, critical, "", us, keep, sentences)
        lost = [u for u in critical if u not in sents]
        state = ask(STATE.format(t=t, ids=", ".join(f"T{u + 1}" for u in lost)), 60 + 45 * len(lost)) if lost else ""
        facts, _ = combine(align, critical, state, us, keep, sentences)
        aligned = len(rows(align, "N", len(sp))) / max(real, 1)
        with path.open("a") as f:
            f.write(json.dumps({"id": vid, "note": note, "units": us, "facts": facts, "aligned": aligned, "harm": harm, "raw": [align, state]}) + "\n")
        print(vid, f"{time.time() - t0:.0f}s lines={len(us)} informative={len(keep)} facts={len(facts)} critical={len(critical)} "
              f"unrecorded={len(lost)} aligned={aligned:.2f}", flush=True)


if __name__ == "__main__":
    main()
