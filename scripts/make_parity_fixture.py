"""Freeze Python's text handling on the sample visits so the browser port can be tested against it."""
import json
from pathlib import Path

from unsaid.examples import context
from unsaid.text import informative, units

ROOT = Path(__file__).resolve().parents[1]
odd = ["", "[doctor] hi , martha . how are you ?\n[patient] i 'm ok , <UNSURE>um</UNSURE> no blood .\n[patient] mm-hmm .",
       "no speaker here\nDr. Lee: Take 5 mg daily, okay?\nPatient: Yes.\r\nPatient: " + "I had pain in my side on Tuesday. " * 14]
cases = [s["transcript"] for s in json.loads((ROOT / "data/samples.json").read_text())] + odd
out = []
for t in cases:
    us = units(t)
    keep = informative(us)
    out.append({"transcript": t, "units": us, "informative": keep, "contexts": [context(us, i) for i in keep]})
(ROOT / "web/test/parity.json").write_text(json.dumps(out, indent=1))
