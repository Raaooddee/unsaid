"""Write fictional visits for extra training data with a small open model, run locally.

No patient data goes in: every visit starts from a random draw of the lists below. Resumable.
"""
import argparse
import json
import random
import time
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "synthetic" / "visits.jsonl"
SETTING = ["family medicine", "urgent care", "emergency department", "telehealth", "cardiology", "orthopedics", "neurology", "gastroenterology",
           "pediatrics (a parent does most of the talking)", "women's health", "psychiatry", "endocrinology", "urology", "dermatology", "pulmonology"]
REASON = ["chest discomfort", "low back pain", "a new rash", "worsening headaches", "belly pain", "shortness of breath", "dizziness", "knee pain after a fall",
          "tiredness for months", "trouble sleeping and low mood", "blood sugar follow-up", "blood pressure follow-up", "a cough that will not go away",
          "burning when urinating", "palpitations", "a swollen leg", "numbness in one hand", "vomiting and diarrhea", "weight loss without trying",
          "follow-up after surgery", "a lump they noticed", "blurry vision", "heavy periods", "fever for three days", "review of test results"]
DETAIL = ["a serious drug allergy", "stopping a prescribed medicine on their own", "a red-flag symptom mentioned in passing", "a close relative who had the disease young",
          "taking an over-the-counter medicine or supplement that could interact", "a past operation or implant", "heavy alcohol use", "a possible pregnancy",
          "a fall or blackout they nearly forgot to mention", "thoughts of self-harm", "missed doses because of cost", "a reaction to a past anesthetic or contrast dye",
          "an abnormal test result from another clinic", "a specific warning about when to go to the emergency room", "a denied symptom that rules out something serious"]
VISIT = """Write the full spoken conversation of a fictional {setting} visit.
Patient: {age} years old, here for {reason}.
Somewhere in the visit, these come up naturally and without emphasis: {d1}; {d2}.

Rules:
- 20 to 24 turns in total, then stop. Start every turn with "Doctor:" or "Patient:" on its own line.
- Sound like real speech: short answers, small talk, people going off topic, unfinished thoughts.
- Cover history, medicines, a brief exam or results, and a plan with doses and follow-up.
- Use made-up details. No stage directions, no headings, no summary."""
NOTE = """Write the clinical note a careful clinician would file for this visit.

{visit}

Rules:
- Use capitalised section headings on their own lines, such as HISTORY OF PRESENT ILLNESS and PLAN.
- Full sentences, one fact or two per sentence. State each fact in one place only.
- Record every symptom (including denied ones), medicine, dose, allergy, relevant history, finding and instruction.
- Only include what was said. No bullet points, no markdown."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=60)
    ap.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    a = ap.parse_args()
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler
    model, tok = load(a.model)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["id"] for x in OUT.open()} if OUT.exists() else set()

    def ask(prompt, budget, temp):
        msg = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=False)
        return generate(model, tok, msg, max_tokens=budget, sampler=make_sampler(temp=temp, top_p=0.95)).strip()

    for i in range(a.count):
        if f"syn-{i}" in done:
            continue
        rng, t = random.Random(i), time.time()
        mx.random.seed(i)
        d1, d2 = rng.sample(DETAIL, 2)
        plan = {"setting": rng.choice(SETTING), "reason": rng.choice(REASON), "age": rng.randint(19, 84), "d1": d1, "d2": d2}
        visit = ask(VISIT.format(**plan), 1500, 0.8)
        turns = [x for x in visit.splitlines() if x.startswith(("Doctor:", "Patient:"))]
        note = ask(NOTE.format(visit="\n".join(turns)), 700, 0.3)
        with OUT.open("a") as f:
            f.write(json.dumps({"id": f"syn-{i}", "plan": plan, "dialogue": "\n".join(turns), "note": note}) + "\n")
        print(f"syn-{i} {time.time() - t:.0f}s turns={len(turns)} words={len(visit.split())} note={len(note.split())}", flush=True)


if __name__ == "__main__":
    main()
