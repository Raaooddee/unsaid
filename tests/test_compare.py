import random

import pytest

from unsaid.scoring import detection_at

pytest.importorskip("torch")


def test_fast_cutoff_agrees_with_the_reference():
    from scripts.compare_versions import caught_within
    rng = random.Random(0)
    for _ in range(200):
        bad, clean = ([round(rng.random(), 1 + rng.randrange(3)) for _ in range(rng.randint(3, 60))] for _ in range(2))
        assert caught_within(bad, clean, 0.062) == pytest.approx(detection_at([-x for x in bad], [-x for x in clean], 0.062)[0])
