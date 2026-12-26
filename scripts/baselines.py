"""End-to-end baselines with no trained model: how well does the note cover the transcript?"""
import json
import math
import re
import sys
from collections import Counter

from unsaid.data import ROOT, clean_key, eval_pairs, transcript
from unsaid.scoring import bootstrap_ci, detection_at, paired_discrimination

pairs = eval_pairs()
notes = {clean_key(p): (p["clean"], p) for p in pairs} | {p["pair_id"]: (p["errored"], p) for p in pairs}


def turns(text):
    text = re.sub(r"<[^>]+>", " ", text)
    lines = [re.sub(r"^\W*(doctor|patient|[\w ]{1,20})\W*[:\]]\s*", "", x, flags=re.I).strip() for x in text.splitlines()]
    return [x for x in lines if len(x.split()) >= 5]


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.split()) >= 2]


def lexical():
    tok = lambda s: set(re.findall(r"[a-z]{3,}|\d+", s.lower()))
    docs = {p["key"]: tok(transcript(p)) for p in pairs}
    df = Counter(w for d in docs.values() for w in d)
    idf = {w: math.log(len(docs) / n) for w, n in df.items()}
    out = {}
    for k, (text, p) in notes.items():
        t, n = docs[p["key"]], tok(text)
        out[k] = sum(idf[w] for w in t & n) / sum(idf[w] for w in t)
    return out


def embedding():
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="mps")
    T = {p["key"]: turns(transcript(p)) for p in pairs}
    S = {k: sentences(v[0]) for k, v in notes.items()}
    uniq = sorted({s for v in [*T.values(), *S.values()] for s in v}, key=len)
    vec = m.encode(uniq, batch_size=256, normalize_embeddings=True, convert_to_numpy=True)
    ix = {s: i for i, s in enumerate(uniq)}
    get = lambda ss: vec[[ix[s] for s in ss]]
    return {k: float((get(T[p["key"]]) @ get(S[k]).T).max(1).mean()) for k, (_, p) in notes.items()}


name = sys.argv[1]
score = {"lexical": lexical, "embedding": embedding}[name]()
ckeys = {clean_key(p) for p in pairs}
res = {"method": name}
for label, om in (("omissions", True), ("commissions", False)):
    ps = [p for p in pairs if (p["type"] == "omit") == om]
    st = lambda xs: paired_discrimination((score[p["pair_id"]], score[clean_key(p)]) for p in xs)
    res[label] = [round(st(ps), 3), *(round(x, 3) for x in bootstrap_ci(ps, lambda p: p["key"], st))]
om = [score[p["pair_id"]] for p in pairs if p["type"] == "omit"]
res["ceiling_detection_at_6.2%_fa"] = [round(x, 3) for x in detection_at(om, [score[k] for k in ckeys], 0.0625)]
(ROOT / "runs").mkdir(exist_ok=True)
(ROOT / "runs" / f"baseline_{name}.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res))
