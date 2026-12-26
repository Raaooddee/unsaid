from scripts.label_teacher import combine, critical_lines, rows, spoken

US = [{"speaker": "patient", "text": t} for t in "abcd"]


def test_rows_ignore_invented_and_repeated_ids():
    assert rows("T1: A\nT1: C\nT9: A\nnonsense\n- T2: B", "T", 3) == {0: "A", 1: "B"}


def test_combine_links_lines_to_the_sentences_that_record_them():
    align = "N1: T1, T2\nN2: T2\nN3: T2, T3, T99"
    facts, _ = combine(align, [3, 1], "T4: Allergic to penicillin.", US, [1, 2, 3], ["PLAN", "x.", "y."])
    assert [(f["units"], f["imp"], f["sents"]) for f in facts] == [([1], "C", [1, 2]), ([2], "S", [2]), ([3], "C", [])]


def test_a_sentence_linked_to_most_of_the_visit_is_ignored():
    us = US * 5
    align = "N1: " + ", ".join(f"T{i}" for i in range(1, 13))
    assert combine(align, [], "", us, list(range(20)), ["Status post transplant."])[0] == []


def test_critical_lines_are_ranked_and_capped():
    assert critical_lines({0: 9.0, 1: 2.0, 2: 7.0, 3: 8.0}, 7) == [0, 3]
    assert critical_lines({0: 1.0}, 7) == []


def test_a_short_answer_keeps_its_question():
    us = [{"speaker": "doctor", "text": "Are you taking the immunosuppressants?"}, {"speaker": "patient", "text": "Yes, I am."}]
    assert "immunosuppressants" in spoken(us, 1) and "answering" not in spoken(us, 0)
