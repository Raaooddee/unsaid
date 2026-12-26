"""Download the public datasets into data/raw (all CC BY 4.0)."""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
LOCK = Path(__file__).resolve().parents[1] / "data" / "sources.lock.json"
HF = "https://huggingface.co"
BENCH = "datasets/ComposoAI/OmissionBench"


def get(url):
    with urlopen(Request(url, headers={"User-Agent": "dataset-fetch"}), timeout=90) as r:
        return r.read()


def lock():
    """Pin exact upstream revisions once, so every later run scores the same data."""
    if LOCK.exists():
        return json.loads(LOCK.read_text())
    gh = lambda repo: json.loads(get(f"https://api.github.com/repos/{repo}/commits/HEAD"))["sha"]
    pins = {
        "omissionbench": json.loads(get(f"{HF}/api/{BENCH}"))["sha"],
        "aci": gh("wyim/aci-bench"),
        "mts": gh("abachaa/MTS-Dialog"),
    }
    LOCK.write_text(json.dumps(pins, indent=2) + "\n")
    return pins


def main():
    pins = lock()
    rev = pins["omissionbench"]
    tree, url = [], f"{HF}/api/{BENCH}/tree/{rev}?recursive=true&limit=1000"
    while url:  # the listing is paginated and truncates silently at 1000 entries
        with urlopen(url, timeout=90) as r:
            tree += [x["path"] for x in json.load(r) if x["type"] == "file"]
            nxt = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link") or "")
        url = nxt and nxt[1]
    keep = [p for p in tree if p.startswith(("pairs/", "transcripts/"))
            or p in ("LICENSE", "NOTICE", "ATTRIBUTION.md")
            or (p.startswith("judgements/judges/w2-") and not p.endswith(".gz"))]
    jobs = [(f"{HF}/{BENCH}/resolve/{rev}/{p}", RAW / "omissionbench" / p) for p in keep]
    aci = f"https://raw.githubusercontent.com/wyim/aci-bench/{pins['aci']}/data/challenge_data"
    # Only the official train split: OmissionBench draws its ACI visits from the others.
    jobs.append((f"{aci}/train.csv", RAW / "aci" / "train.csv"))
    mts = f"https://raw.githubusercontent.com/abachaa/MTS-Dialog/{pins['mts']}/Main-Dataset"
    for split in ("TrainingSet", "ValidationSet"):
        jobs.append((f"{mts}/MTS-Dialog-{split}.csv", RAW / "mts" / f"{split}.csv"))

    def save(job):
        src, dst = job
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(dst.suffix + ".part")
            tmp.write_bytes(get(src))
            tmp.rename(dst)

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(save, jobs))
    n = len(list((RAW / "omissionbench" / "transcripts").rglob("*.txt")))
    if n != 141:
        raise SystemExit(f"expected 141 transcripts, found {n}")
    print(f"{len(jobs)} files in {RAW}")


if __name__ == "__main__":
    sys.exit(main())
