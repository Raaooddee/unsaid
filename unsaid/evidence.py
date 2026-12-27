"""Pick the few note sentences that could record a line, so the Checker reads those and not the whole note."""
import math
import re
from collections import Counter

from unsaid.text import note_spans

KEEP = 12
_COMMON = ("the and you have that this for with was are but not has had she her him his they your like just okay yeah know going "
           "really been about will what when then from there were patient doctor")


def words(text):
    """First five letters of each word, so 'wheezing' meets 'wheezes'."""
    return {w[:5] for w in re.findall(r"[a-z]{3,}|[0-9]+", text.lower())} - _STOP


_STOP = {w[:5] for w in _COMMON.split()}


def evidence(note, line, keep=KEEP):
    """The best matching sentences by shared rare words, in note order. Ties keep the earlier sentence."""
    sents = [note[a:b] for a, b in note_spans(note)]
    if len(sents) <= keep:
        return "\n".join(sents)
    docs = [words(s) for s in sents]
    seen, q = Counter(w for d in docs for w in d), words(line)
    score = [sum(math.log(1 + len(docs) / seen[w]) for w in sorted(q & d)) / (1 + 0.02 * len(d)) for d in docs]
    return "\n".join(sents[i] for i in sorted(sorted(range(len(docs)), key=lambda i: -score[i])[:keep]))
