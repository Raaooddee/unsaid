from unsaid.text import delete_spans, note_spans, units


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
