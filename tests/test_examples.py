import random

from unsaid.examples import paired_examples, checker_examples, finder_labels, repair, unit_labels, variants

VISIT = {
    "id": "t", "bad_rows": 0,
    "note": "HPI\n\nHe has a cough. He takes aspirin.\n\nPLAN\n\nContinue aspirin.",
    "units": [{"speaker": "patient", "text": t} for t in ("hello", "I cough", "I take aspirin", "penicillin gives me a rash")],
    "facts": [
        {"imp": "S", "units": [1], "sents": [1], "fact": "Has a cough."},
        {"imp": "C", "units": [2], "sents": [2, 4], "fact": "Takes aspirin."},
        {"imp": "C", "units": [3], "sents": [], "fact": "Allergic to penicillin."},
    ],
}


def test_repair_adds_only_what_was_missing():
    note, located = repair(VISIT)
    assert note.startswith(VISIT["note"]) and note.endswith("Allergic to penicillin.")
    for f, spans in located:
        assert spans and all(note[a:b] for a, b in spans)


def test_a_removed_fact_is_gone_everywhere_and_nothing_else_is():
    clean, *rest = variants(VISIT, random.Random(0), 3)
    assert clean[1:] == ([], [])
    for note, missing, _ in rest:
        gone = {f["fact"] for f in missing}
        assert ("aspirin" in note) == ("Takes aspirin." not in gone)
        assert ("cough" in note) == ("Has a cough." not in gone)
        assert "penicillin" in note  # it was not located in the original, so it is never removed
        assert len(gone) == 1


def test_labels():
    assert finder_labels(VISIT) == [0, 1, 2, 2]
    assert unit_labels(VISIT, [VISIT["facts"][1]]) == {1: 1, 2: 0, 3: 1}
    ex = list(checker_examples(VISIT))
    assert {e["recorded"] for e in ex} == {0, 1}
    assert all("hello" not in e["line"].split(">>")[1] for e in ex)


def test_partly_removed_facts_are_left_unlabelled():
    v = {**VISIT, "facts": [{"imp": "C", "units": [1], "sents": [2], "fact": ""}, {"imp": "S", "units": [2], "sents": [2, 4], "fact": ""}]}
    _, (note, missing, damaged) = variants(v, random.Random(0), 1)
    assert "He takes aspirin" not in note
    assert unit_labels(v, missing, damaged) == {1: 0}


def test_lines_the_note_never_mentions_become_missing_examples():
    from unsaid.examples import checker_examples
    us = [{"speaker": "patient", "text": t} for t in ("I smoke daily.", "My dog is brown.", "I take aspirin.")]
    v = {"id": "x", "note": "He smokes daily.\n\nHe takes aspirin.", "units": us, "recorded": {"0": 0.9, "1": 0.01, "2": 0.9},
         "facts": [{"imp": "C", "units": [0], "sents": [0], "fact": ""}, {"imp": "S", "units": [2], "sents": [1], "fact": ""}]}
    dog = [e for e in checker_examples(v) if "dog is brown" in e["line"].split(">>")[1]]
    assert dog and all(e["recorded"] == 0 for e in dog)


def test_pairs_show_one_line_with_and_without_its_fact():
    ex = list(paired_examples(VISIT))
    assert ex and len(ex) % 2 == 0
    for with_fact, without in zip(ex[::2], ex[1::2]):
        assert with_fact["line"] == without["line"] and with_fact["note"] != without["note"]
        assert (with_fact["recorded"], without["recorded"]) == (1, 0)
