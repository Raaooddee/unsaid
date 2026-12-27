from unsaid.evidence import evidence


def test_keeps_the_matching_sentences_in_note_order():
    note = "PLAN\n\nShe wheezes at night. " + "The knee looks normal. " * 20 + "Start albuterol today."
    out = evidence(note, "patient: i start wheezing\n>> doctor: let's try albuterol", keep=2)
    assert out == "She wheezes at night.\nStart albuterol today."


def test_short_note_is_kept_whole():
    assert evidence("HPI\n\nCough for a week.", "patient: my foot hurts") == "HPI\nCough for a week."
