from scripts.label_teacher import parse


def test_parse_drops_rows_that_cite_lines_that_do_not_exist():
    good = "C | 2,3 | 1 | Allergic to penicillin."
    facts, bad = parse(good + "\nC | 99 | 1 | Made up.\nhello\nS | 1-2 | 0 | Runs daily.", 5, 4)
    assert bad == 2
    assert facts[0] == {"imp": "C", "units": [1, 2], "sents": [0], "fact": "Allergic to penicillin."}
    assert facts[1]["units"] == [0, 1] and facts[1]["sents"] == []
