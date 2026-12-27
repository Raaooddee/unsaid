"""Transcript + note -> ranked omissions, each tied to the exact line where it was said."""
import math
from dataclasses import asdict, dataclass

from unsaid.examples import context
from unsaid.text import informative, units


@dataclass
class Omission:
    line: int
    speaker: str
    text: str
    harm: float
    missing: float
    tier: str  # "alert" for critical omissions, "minor" for the quiet 'also not mentioned' list


def missing_probability(log_odds_recorded):
    return 1 / (1 + math.exp(max(-60.0, min(60.0, log_odds_recorded))))


def rank(us, lines, harm, noted, recorded_log_odds, alert_at, minor_at):
    """An alert needs a line that is dangerous to omit, that a clinician would normally record, and that looks absent."""
    out = []
    for i, h, n, z in zip(lines, harm, noted, recorded_log_odds):
        m = missing_probability(z)
        tier = "alert" if h * n * m >= alert_at else "minor" if n * m >= minor_at else None
        if tier:
            out.append(Omission(i, us[i]["speaker"], us[i]["text"], round(h, 3), round(m, 3), tier))
    return sorted(out, key=lambda o: (o.tier != "alert", -o.harm * o.missing))


def note_score(harm, noted, recorded_log_odds):
    """How strongly the note looks incomplete: its single worst likely omission."""
    return max((h * n * missing_probability(z) for h, n, z in zip(harm, noted, recorded_log_odds)), default=0.0)


def check(transcript, note, find, verify, alert_at, minor_at):
    """find(units, lines) -> (harm, noted); verify(note, [line context]) -> log-odds that each is recorded."""
    us = units(transcript)
    lines = informative(us)
    if not lines or not note.strip():
        raise ValueError("need a transcript with spoken content and a non-empty note")
    harm, noted = find(us, lines)
    z = verify(note, [context(us, i) for i in lines])
    return {"units": us, "omissions": [asdict(o) for o in rank(us, lines, harm, noted, z, alert_at, minor_at)],
            "score": note_score(harm, noted, z), "lines_checked": len(lines)}
