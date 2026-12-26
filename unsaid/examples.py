"""Turn labelled visits into training examples whose answers are known by construction."""
import random
import re

from unsaid.text import delete_spans, note_spans


def context(us, i):
    """A transcript line plus the one before it, so 'No, never' keeps the question it answers."""
    prev = f"{us[i - 1]['speaker']}: {us[i - 1]['text']}\n" if i else ""
    return f"{prev}>> {us[i]['speaker']}: {us[i]['text']}"


def repair(visit):
    """Append the facts the original note left out, giving a note that records every labelled fact.

    Returns (note, [(fact, spans that state it)]).
    """
    note, spans = visit["note"].rstrip(), note_spans(visit["note"])
    located = []
    missing = [f for f in visit["facts"] if not f["sents"]]
    for f in visit["facts"]:
        if f["sents"]:
            located.append((f, [spans[i] for i in f["sents"]]))
    if missing:
        note += "\n\nADDITIONAL HISTORY\n\n"
        for f in missing:
            start = len(note)
            note += f["fact"]
            located.append((f, [(start, len(note))]))
            note += " "
    return note.rstrip(), located


def variants(visit, rng, n):
    """Yield (note, missing facts): the repaired note, then copies with one fact fully removed."""
    note, located = repair(visit)
    yield note, []
    order = sorted(located, key=lambda x: ("CSP".index(x[0]["imp"]), rng.random()))
    for f, spans in order[:n]:
        gone = set(spans)
        # Deleting a sentence can take neighbours with it, so every fact left without a home is missing.
        yield delete_spans(note, gone), [g for g, s in located if set(s) <= gone]


def unit_labels(visit, missing):
    """{unit index: 1 if every fact said there is recorded, else 0}, for units that carry a fact."""
    lost = {id(f) for f in missing}
    out = {}
    for f in visit["facts"]:
        for u in f["units"]:
            out[u] = min(out.get(u, 1), int(id(f) not in lost))
    return out


def checker_examples(visit, seed=0, n=12, recorded_per_note=6):
    rng = random.Random(f"{seed}-{visit['id']}")
    for note, missing in variants(visit, rng, n):
        labels = unit_labels(visit, missing)
        gone = [u for u, y in labels.items() if y == 0]
        kept = [u for u, y in labels.items() if y == 1]
        for u in gone + rng.sample(kept, min(recorded_per_note, len(kept))):
            yield {"visit": visit["id"], "note": note, "line": context(visit["units"], u), "recorded": labels[u]}


def finder_labels(visit):
    """Importance of each transcript line: 2 critical, 1 useful or minor, 0 nothing to record."""
    out = [0] * len(visit["units"])
    for f in visit["facts"]:
        for u in f["units"]:
            out[u] = max(out[u], 2 if f["imp"] == "C" else 1)
    return out


def usable(visit, min_facts=3):
    """Drop visits the labeller plainly failed on."""
    rows = len(visit["facts"]) + visit["bad_rows"]
    return len(visit["facts"]) >= min_facts and visit["bad_rows"] <= 0.3 * rows and bool(re.search(r"\w", visit["note"]))
