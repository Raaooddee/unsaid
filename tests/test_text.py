from unsaid.text import delete_spans, informative, is_heading, note_spans, units


def test_units_handle_all_three_transcript_styles():
    t = "[doctor] hi , martha . how are you ?\nPatient: <UNSURE>Um</UNSURE> no blood.\nDoctor: <UNIN/>\nstill talking"
    assert units(t) == [
        {"speaker": "doctor", "text": "hi, martha. how are you?"},
        {"speaker": "patient", "text": "Um no blood."},
        {"speaker": "patient", "text": "still talking"},
    ]


def test_long_turns_are_split_without_losing_words():
    t = "Doctor: " + "one two three four five six seven eight nine ten. " * 10
    u = units(t)
    assert len(u) == 3 and sum(len(x["text"].split()) for x in u) == 100


def test_deleting_a_sentence_leaves_the_rest_untouched():
    note = "HPI:\n\nHe has a cough. He is allergic to penicillin. Temp was 99.7 today.\n\nPLAN\n\nRest."
    spans = note_spans(note)
    assert [note[a:b] for a, b in spans][1:4] == ["He has a cough.", "He is allergic to penicillin.", "Temp was 99.7 today."]
    assert delete_spans(note, [spans[2]]) == note.replace(" He is allergic to penicillin.", "")
    assert delete_spans(note, []) == note


def test_empty_input():
    assert units("") == [] and note_spans("") == []


def test_only_lines_that_can_carry_a_fact_are_kept():
    us = units("""Doctor: Any fever or chills?
Patient: No.
Doctor: Okay.
Patient: Mm-hmm.
Doctor: I want you to stop the ibuprofen, okay?
Patient: You got it.
Doctor: When did it start?
Patient: Monday.
Doctor: Do you have any allergies to medicines?""")
    # An unanswered final question is kept: the note may need to say it was asked.
    assert [us[i]["text"] for i in informative(us)] == ["No.", "I want you to stop the ibuprofen, okay?", "Monday.", "Do you have any allergies to medicines?"]


def test_headings():
    assert is_heading("HISTORY OF PRESENT ILLNESS") and is_heading("Social history:")
    assert not is_heading("Arthritis.") and not is_heading("No known drug allergies.")
