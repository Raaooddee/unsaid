"""Second labelling pass: is each line really in the note? Then complete the note where it is not.

The first pass asks 'which lines does this sentence come from', which leaves two gaps: a line can be linked to a
sentence that records only part of it, and a useful line can be linked to nothing. Both made 'complete' notes incomplete.
Writes data/raw/labels/{source}.audited.jsonl. Resumable.
"""
import argparse
import json
import time

from scripts.label_teacher import CRITICAL, OUT, STATE, choice_probs, rows, spoken

ADD_AT = 4.0  # expected harm above which a missing line is written into the note
PREFIX = """Below are a doctor visit and the note written about it.

VISIT
{t}

NOTE
{n}

I will name one line of the visit. Say whether the note records the medical information in that line, in any wording. If the most important detail of the line is not in the note, the answer is No.

"""
ASK = """Line T{i}: {x}
Is this recorded in the note? Answer Yes or No."""


def audited(facts, recorded, harm, said):
    """Keep links the second pass agrees with; add a statement for harmful lines it cannot find in the note."""
    linked, out = {f["units"][0]: f for f in facts if f["sents"]}, []
    for u, p in sorted(recorded.items()):
        if p >= 0.5:
            out += [linked[u]] if u in linked else []
        elif u in said and harm[u] >= ADD_AT:
            out.append({"imp": "C" if harm[u] >= CRITICAL else "S", "units": [u], "sents": [], "fact": said[u]})
    return out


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
    path = OUT / f"{a.source}.audited.jsonl"
    done = {json.loads(x)["id"] for x in path.open()} if path.exists() else set()
    for v in [v for v in map(json.loads, (OUT / f"{a.source}.jsonl").open()) if v["id"] not in done][: a.limit]:
        t0, us, harm = time.time(), v["units"], {int(k): h for k, h in v["harm"].items()}
        t = "\n".join((f"T{i + 1}. " if i in harm else "   ") + f"{u['speaker']}: {u['text']}" for i, u in enumerate(us))
        probs = choice_probs(model, tok, PREFIX.format(t=t, n=v["note"]), {i: ASK.format(i=i + 1, x=spoken(us, i)) for i in harm}, ["Yes", "No"])
        recorded = {i: round(p[0], 3) for i, p in probs.items()}
        lost = [i for i in sorted(harm) if recorded[i] < 0.5 and harm[i] >= ADD_AT]
        msg = tok.apply_chat_template([{"role": "user", "content": STATE.format(t=t, ids=", ".join(f"T{i + 1}" for i in lost))}], add_generation_prompt=True, enable_thinking=False)
        said = rows(generate(model, tok, msg, max_tokens=60 + 60 * len(lost)), "T", len(us)) if lost else {}
        before = len(v["facts"])
        v |= {"facts": audited(v["facts"], recorded, harm, said), "recorded": recorded}
        with path.open("a") as f:
            f.write(json.dumps(v) + "\n")
        print(v["id"], f"{time.time() - t0:.0f}s facts {before} -> {len(v['facts'])}, added {sum(not f['sents'] for f in v['facts'])} of {len(lost)} missing", flush=True)


if __name__ == "__main__":
    main()
