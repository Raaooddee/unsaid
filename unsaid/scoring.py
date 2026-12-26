"""OmissionBench metrics. Scores are note quality: lower means more likely flawed."""
import random
from collections import defaultdict


def paired_discrimination(scores):
    """Share of (errored, clean) pairs where the errored note scores lower; ties count half."""
    scores = list(scores)
    if not scores:
        raise ValueError("no pairs to score")
    return sum(1.0 if e < c else 0.5 if e == c else 0.0 for e, c in scores) / len(scores)


def rate(flags):
    flags = list(flags)
    if not flags:
        raise ValueError("no notes to score")
    return sum(map(bool, flags)) / len(flags)


def detection_at(errored, clean, budget):
    """Best detection whose false-alarm rate on clean notes stays within budget.

    Picks the threshold on the data it scores, so it is a ceiling, not a deployable result.
    Returns (detection, false_alarms); a note is flagged when its score is below the threshold.
    """
    best = (0.0, 0.0)
    for t in sorted(set(errored) | set(clean)) + [float("inf")]:
        fa = rate(c < t for c in clean)
        if fa <= budget:
            best = max(best, (rate(e < t for e in errored), fa), key=lambda x: (x[0], -x[1]))
    return best


def bootstrap_ci(items, group, stat, n=2000, seed=0):
    """95% interval resampling whole consultations, since pairs from one visit are correlated."""
    groups = defaultdict(list)
    for it in items:
        groups[group(it)].append(it)
    groups = list(groups.values())
    rng = random.Random(seed)
    vals = sorted(stat([x for g in rng.choices(groups, k=len(groups)) for x in g]) for _ in range(n))
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]
