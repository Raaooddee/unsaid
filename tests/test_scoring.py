import pytest

from unsaid.scoring import bootstrap_ci, detection_at, paired_discrimination, rate


def test_paired_counts_ties_as_half():
    assert paired_discrimination([(1, 2), (2, 2), (3, 2)]) == 0.5
    assert paired_discrimination([(1, 2)]) == 1.0


def test_constant_judge_is_chance_and_never_detects_within_budget():
    assert paired_discrimination([(5, 5)] * 10) == 0.5
    assert detection_at([5] * 10, [5] * 10, 0.1) == (0.0, 0.0)


def test_detection_respects_false_alarm_budget():
    clean = [1, 5, 6, 7, 8, 9, 10, 10, 10, 10]
    errored = [0, 0, 2, 9]
    assert detection_at(errored, clean, 0.0) == (0.5, 0.0)
    assert detection_at(errored, clean, 0.1) == (0.75, 0.1)


def test_empty_input_is_an_error_not_a_score():
    with pytest.raises(ValueError):
        paired_discrimination([])
    with pytest.raises(ValueError):
        rate([])


def test_bootstrap_resamples_groups():
    items = [("a", (1, 2))] * 50 + [("b", (2, 1))] * 50
    lo, hi = bootstrap_ci(items, lambda x: x[0], lambda xs: paired_discrimination(x[1] for x in xs))
    assert (lo, hi) == (0.0, 1.0)  # two visits only, so the interval must stay wide
