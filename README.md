# Unsaid

Looks for what an AI-written medical note left out.

AI scribes listen to a doctor's visit and write the note. A wrong fact is there on the page to catch. A missing one, such as an allergy the patient mentioned once, is not. Unsaid reads the conversation and the note, then points to lines that look missing.

Two small models do this inside your browser. Text you paste is never sent anywhere.

**This is a research demo, not medical advice or a medical device.** The sample visits are fictional.

<!-- RESULTS: live link, screenshot and test table go here once the final test has been run -->

## How it works

```mermaid
flowchart LR
  V[Visit transcript] --> L[Split into lines,<br/>drop small talk]
  L --> F[Finder<br/>harmful to omit?<br/>normally recorded?]
  F --> T[20 most<br/>important lines]
  T --> C[Checker<br/>does the note<br/>record this line?]
  N[Note] --> C
  C --> S[harm x would be recorded<br/>x chance it is missing]
  S --> A[Alert]
  S --> Q[Quiet list:<br/>also not mentioned]
```

- **Finder**: ModernBERT-base, reads the whole visit once and scores every line.
- **Checker**: ModernBERT-base already trained to judge whether one text supports another, then trained further on notes with one fact removed.
- Both are stored with 8-bit weights and run with ONNX Runtime in a Web Worker. The first check downloads about 335 MB.

## Key decisions

**Train on answers known by construction.** No public dataset marks what a note left out. So the training code takes a visit, adds back any fact its note missed, then deletes one fact at a time. Which line is missing is known because the code removed it.

**Judge it at a fixed false-alarm rate.** Ranking a flawed note below its complete twin sounds like a good test, but counting shared words already gets 91% on it, and catches about 8% of omissions once false alarms are held near 6%. An alert that fires all the time gets ignored, so that second number is the one that matters.

**Keep the test sealed.** OmissionBench is never used for training or tuning. The test script refuses to run until the alert cutoff is committed to git.

**Store weights in 8 bits, calculate in normal precision.** A test comparing the browser with Python caught the browser losing an alert Python found. The browser runtime does 8-bit integer arithmetic less accurately. Keeping only the stored weights in 8 bits gives identical scores in both, and runs faster.

**Leave out a training set that broke the rules.** MTS-Dialog has an open license, but its notes come from de-identified real patients. This project uses no real patient records, so a small local model wrote 110 fictional visits instead.

**Run in the browser.** Medical text stays on the device, and there is no server or API key to abuse. The cost is a large first download.

## Limitations

- What counts as important was learned from an open AI model's ratings, not from clinicians.
- Those labels are noisy. In a check of 24 training deletions, 19 were right, 3 wrong and 2 debatable.
- It looks only for omissions. It does not catch facts that were made up or changed.
- Training and test visits are acted or written, and in English. Real clinics will be messier.
- A clean result does not prove a note is complete.

## Run it

Needs Python 3.11 and Node 24. Labelling uses MLX, so it needs an Apple Silicon Mac; training was done on a 16 GB M4.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
export PYTHONPATH=.
.venv/bin/python -m pytest                      # tests, no downloads needed
.venv/bin/python scripts/fetch_data.py          # datasets at pinned versions

# Labels and extra fictional visits, made locally
python -m venv .venv-teacher && .venv-teacher/bin/pip install mlx-lm==0.32.2
.venv-teacher/bin/python scripts/make_visits.py --count 110
.venv-teacher/bin/python scripts/label_teacher.py --source aci
.venv-teacher/bin/python scripts/label_teacher.py --source syn
.venv-teacher/bin/python scripts/audit_labels.py --source aci
.venv-teacher/bin/python scripts/audit_labels.py --source syn

# Train on everything, export, test, and fill in the site
.venv/bin/python scripts/train_checker.py --fold -1
.venv/bin/python scripts/train_finder.py --fold -1
.venv/bin/python scripts/export_onnx.py checker --path models/checker
.venv/bin/python scripts/export_onnx.py finder --path models/finder
.venv/bin/python scripts/evaluate.py test --checker models/checker --finder models/finder
.venv/bin/python scripts/make_site_data.py
.venv/bin/python scripts/package_web.py
cd web && npm ci && npm run dev
```

The alert cutoff in `data/thresholds.json` comes from `train_*.py --fold 0..4`, then `evaluate.py dev` for each fold and `evaluate.py tune`.

## Data and license

Code is MIT. Data and model credits are in [CREDITS.md](CREDITS.md).
