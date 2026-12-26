import pytest

from unsaid.finder import layout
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
    assert note_score([1.0], [-1e9]) == pytest.approx(1.0)
    assert note_score([1.0], [1e9]) == pytest.approx(0.0)
    assert note_score([], []) == 0.0


def test_layout_ranges_point_at_the_right_text():
    text, spans = layout([{"speaker": "doctor", "text": "Hi there."}, {"speaker": "patient", "text": "Hello."}])
    assert [text[a:b] for a, b in spans] == ["doctor: Hi there.", "patient: Hello."]
