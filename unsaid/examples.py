"""Turn labelled visits into training examples whose answers are known by construction."""
import random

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
    """Yield (note, missing facts, damaged facts): the repaired note, then copies with one fact removed.

    A damaged fact lost some of its sentences but not all, so its true label is unknown.
    """
    note, located = repair(visit)
    yield note, [], []
    # Only remove facts the labeller located in the original note. When it found none, the note may still
    # state the fact somewhere, so a removal could not be trusted.
    order = sorted((x for x in located if x[0]["sents"]), key=lambda x: ("CSP".index(x[0]["imp"]), rng.random()))
    for f, spans in order[:n]:
        gone = set(spans)
        # Deleting a sentence can take neighbours with it, so every fact left without a home is missing.
        yield (delete_spans(note, gone), [g for g, s in located if set(s) <= gone],
               [g for g, s in located if set(s) & gone and not set(s) <= gone])


def unit_labels(visit, missing, damaged=()):
    """{unit index: 1 if what was said there is recorded, else 0}; units with an unknown answer are left out."""
    lost, unsure = {id(f) for f in missing}, {u for f in damaged for u in f["units"]}
    out = {}
    for f in visit["facts"]:
        for u in f["units"]:
            if u not in unsure:
                out[u] = min(out.get(u, 1), int(id(f) not in lost))
    return out


def paired_examples(visit, seed=0, n=12):
    """Each removed fact's line twice: against the complete note (recorded) and the note without it (missing).

    The line is the same in both, so it cannot be judged by how it sounds, only by reading the note.
    """
    versions = variants(visit, random.Random(f"{seed}-{visit['id']}"), n)
    whole, _, _ = next(versions)
    for note, missing, damaged in versions:
        for u in (u for u, y in unit_labels(visit, missing, damaged).items() if y == 0):
            for text, y in ((whole, 1), (note, 0)):
                yield {"visit": visit["id"], "note": text, "line": context(visit["units"], u), "recorded": y}


def checker_examples(visit, seed=0, n=12, recorded_per_note=6):
    rng = random.Random(f"{seed}-{visit['id']}")
    # Lines the audit is sure this note never mentions, which no other example covers.
    has_fact = {u for f in visit["facts"] for u in f["units"]}
    never = [int(u) for u, p in visit.get("recorded", {}).items() if p < 0.2 and int(u) not in has_fact]
    for note, missing, damaged in variants(visit, rng, n):
        labels = unit_labels(visit, missing, damaged)
        gone = [u for u, y in labels.items() if y == 0]
        kept = [u for u, y in labels.items() if y == 1]
        for u in gone + rng.sample(kept, min(recorded_per_note, len(kept))):
            yield {"visit": visit["id"], "note": note, "line": context(visit["units"], u), "recorded": labels[u]}
        for u in rng.sample(never, min(1, len(never))):
            yield {"visit": visit["id"], "note": note, "line": context(visit["units"], u), "recorded": 0}


def finder_labels(visit):
    """Importance of each transcript line: 2 critical, 1 useful or minor, 0 nothing to record."""
    out = [0] * len(visit["units"])
    for f in visit["facts"]:
        for u in f["units"]:
            out[u] = max(out[u], 2 if f["imp"] == "C" else 1)
    return out


def usable(visit):
    """Drop visits where the labeller skipped much of the transcript or note."""
    return len(visit["facts"]) >= 3 and visit["aligned"] >= 0.9
