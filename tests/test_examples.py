import random

from unsaid.examples import checker_examples, finder_labels, repair, unit_labels, variants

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
    assert clean[1] == []
    for note, missing in rest:
        gone = {f["fact"] for f in missing}
        assert ("aspirin" in note) == ("Takes aspirin." not in gone)
        assert ("cough" in note) == ("Has a cough." not in gone)
        assert ("penicillin" in note) == ("Allergic to penicillin." not in gone)
        assert len(gone) == 1


def test_labels():
    assert finder_labels(VISIT) == [0, 1, 2, 2]
    assert unit_labels(VISIT, [VISIT["facts"][1]]) == {1: 1, 2: 0, 3: 1}
    ex = list(checker_examples(VISIT))
    assert {e["recorded"] for e in ex} == {0, 1}
    assert all("hello" not in e["line"].split(">>")[1] for e in ex)
