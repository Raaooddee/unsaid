import pytest

from unsaid.finder import encode
from unsaid.pipeline import check, note_score

T = "Doctor: Any allergies to medicines?\nPatient: Penicillin, my throat closed up.\nPatient: I also walk the dog every morning.\nDoctor: Your blood pressure is fine today."


def run(note, z):
    return check(T, note, lambda us, ix: ([0.9, 0.1, 0.3], [0.9, 0.5, 0.8]), lambda n, c: z, alert_at=0.5, minor_at=0.4)


def test_dangerous_and_absent_is_an_alert_and_the_rest_is_quiet():
    r = run("BP normal.", [-4, -4, 4])
    assert [(o["text"], o["tier"]) for o in r["omissions"]] == [
        ("Penicillin, my throat closed up.", "alert"), ("I also walk the dog every morning.", "minor")]


def test_a_complete_note_raises_nothing():
    assert run("everything", [6, 6, 6])["omissions"] == []


def test_every_omission_quotes_a_real_transcript_line():
    assert all(o["text"] in T for o in run("x", [-9, -9, -9])["omissions"])


def test_empty_inputs_are_refused():
    for t, n in (("", "note"), (T, "  ")):
        with pytest.raises(ValueError):
            check(t, n, None, None, 0.5, 0.5)


def test_extreme_scores_do_not_overflow():
    assert note_score([1.0], [1.0], [-1e9]) == pytest.approx(1.0)
    assert note_score([1.0], [1.0], [1e9]) == pytest.approx(0.0)
    assert note_score([], [], []) == 0.0


class CharTokenizer:
    cls_token_id, sep_token_id = 1, 2

    def __call__(self, text, add_special_tokens):
        return {"input_ids": [ord(c) for c in text]}


def test_every_token_belongs_to_its_own_line():
    ids, _, mask = encode(CharTokenizer(), [{"speaker": "doctor", "text": "Hi."}, {"speaker": "patient", "text": "Yo."}])
    text = lambda row: "".join(chr(i) for i, m in zip(ids[0].tolist(), row.tolist()) if m)
    assert [text(r) for r in mask] == ["doctor: Hi.\n", "patient: Yo.\n"]
    assert mask.sum() == ids.shape[1] - 2  # start and end tokens belong to nobody


def test_a_harmful_line_nobody_would_write_down_does_not_alarm():
    assert note_score([0.9], [0.1], [-9]) < 0.1 < note_score([0.9], [0.9], [-9])
