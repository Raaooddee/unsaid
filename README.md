# Unsaid

Looks for what an AI-written medical note left out.

AI scribes listen to a doctor's visit and write the note. A wrong fact is there on the page to catch. A missing one, such as an allergy the patient mentioned once, is not. Unsaid reads the conversation and the note, then points to lines that look missing.

**[Try it](https://unsaid-theta.vercel.app)**: three sample visits are ready to click, no account needed.

Two small models do this inside your browser. Text you paste is never sent anywhere.

**This is a research demo, not medical advice or a medical device.** The sample visits are fictional.

![A sample visit beside its note. The page points to a line about lost vision that the note left out.](docs/screenshot.png)

## Results

**It misses most omissions.** Tested on [OmissionBench](https://huggingface.co/datasets/ComposoAI/OmissionBench): 293 notes with one fact removed and 112 complete notes.

| Method | Omissions caught | False alarms on complete notes |
|---|---|---|
| **Unsaid**, two small models in the browser | **11.9%** (95% interval 6.3 to 18.5) | 8.0% (3.6 to 13.4) |
| Counting shared words, our baseline | 8.2% | 6.2% |
| GPT-5.4, best simple judge* | 8.3% | 6.5% |
| GPT-5.4, fact list then check* | 24.6% | 2.7% |
| GPT-5.4, tuned prompt with extra reasoning* | 36.9% | 6.2% |

\* From [the benchmark's paper](https://arxiv.org/abs/2608.31016). Not run here.

- **The number flatters it.** Of the 35 incomplete notes it flagged, 26 were also flagged before the fact was removed. Only 9 alerts were caused by the omission.
- **Results depend on the kind of visit.** It caught 28.7% on PriMock visits and 0.8% on ACI-Bench visits.
- **Critical omissions:** 15.2% caught.
- **Speed and cost:** about 20 seconds a note on an M4 laptop's processor. Nothing per use, since the visitor's device does the work.
- **The test was run twice.** The first run caught 13.3% at the same 8.0% false alarms. It was repeated, with the same trained models and cutoffs, after fixing how the models run in the browser. The table shows the second run, which was chosen before its result was known.

The alert cutoff came from 62 practice visits, which were also used to choose the scoring rule.

## A second version that did not win

I tried once to improve it. Version 2 shows the Checker only the 12 note sentences that best match each line, and trains it on matched pairs: the same line against the note with its fact and without it.

On the 62 practice visits it looked much better: 21.0% of omissions caught against 12.7%, both within 6.2% false alarms. But those visits had also been used to choose the design. So before scoring, I fixed the rules in [`data/fresh_visits.json`](data/fresh_visits.json): test both versions once on ACI-Bench visits neither had seen, and switch only if version 2 catches more at 6.2% false alarms.

| 86 unseen visits, 258 notes with one fact removed | Version 1 (live) | Version 2 | Difference (95% interval) |
|---|---|---|---|
| **Caught within 6.2% false alarms** (decides) | **14.7%** | **14.3%** | -0.4 points (-3.9 to 6.6) |
| Caught at its own cutoff | 17.4% | 24.0% | 6.6 (1.2 to 12.4) |
| False alarms at its own cutoff | 8.1% | 12.8% | 4.7 (-1.2 to 10.5) |
| Alerts caused by the removal | 9.3% | 11.6% | 2.3 (0.0 to 5.0) |
| Right line on top, when flagged | 51.1% | 46.8% | -4.3 (-20.3 to 10.1) |
| Seconds a note, laptop GPU | 2.8 | 1.1 | |

**The gain disappeared, so version 1 stayed.** Version 2 catches more at its own cutoff, but it also raises more false alarms. It is about 2.5 times faster, which was not the rule for switching.

- 95 visits were set aside. Nine were dropped before scoring by the same label-quality check used in training.
- The facts and labels here come from an open AI model, not clinicians, so these numbers should not be compared with the OmissionBench table.
- The raw results are in [`web/src/comparison.json`](web/src/comparison.json).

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

**Store weights in 8 bits, calculate in normal precision.** A test comparing the browser with Python caught the browser losing an alert Python found. The browser runtime does 8-bit integer arithmetic less accurately. Keeping only the stored weights in 8 bits gave matching scores on the sample visits, and runs faster.

**Leave out a training set that broke the rules.** MTS-Dialog has an open license, but its notes come from de-identified real patients. This project uses no real patient records, so a small local model wrote 110 fictional visits instead.

**Run in the browser.** Medical text stays on the device, and there is no server or API key to abuse. The cost is a large first download.

## Limitations

- What counts as important was learned from an open AI model's ratings, not from clinicians.
- Those labels are noisy. In a check of 24 training deletions, 19 were right, 3 wrong and 2 debatable.
- It looks only for omissions. It does not catch facts that were made up or changed.
- Training and test visits are acted or written, and in English. Real clinics will be messier.
- The site is on a free plan with 100 GB of traffic a month, roughly 300 first-time model downloads. Past that it pauses; it cannot run up a bill.
- A clean result does not prove a note is complete.

## Run it

To run the site with the trained models (needs Node 24, downloads 335 MB):

```bash
cd web && npm ci && npm run models && npm run dev
```

### Rebuild everything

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
.venv/bin/python scripts/package_web.py         # then cd web && npm ci && npm run dev
```

The alert cutoff in `data/thresholds.json` comes from `train_*.py --fold 0..4`, then `evaluate.py dev` for each fold and `evaluate.py tune`.

To repeat the version 2 comparison:

```bash
.venv-teacher/bin/python scripts/label_teacher.py --source fresh
.venv-teacher/bin/python scripts/audit_labels.py --source fresh
.venv/bin/python scripts/train_checker.py --fold -1 --evidence 12 --pairs --out checker2
.venv/bin/python scripts/compare_versions.py score
.venv/bin/python scripts/compare_versions.py report
```

## Data and license

Code is MIT. Data and model credits are in [CREDITS.md](CREDITS.md).
