# Data and models used

The code is MIT licensed. None of the data below is copied into this repository; `scripts/fetch_data.py` downloads it from the source at a pinned version.

| What | Used for | License |
|---|---|---|
| [ACI-Bench](https://github.com/wyim/aci-bench) (Yim et al., 2023), official train split only | Training and choosing cutoffs | CC BY 4.0 |
| Fictional visits written by Qwen3.5-9B on this machine (`scripts/make_visits.py`) | Extra training visits | Synthetic, no source data |
| [OmissionBench](https://huggingface.co/datasets/ComposoAI/OmissionBench) ([paper](https://arxiv.org/abs/2608.31016)) | Final test only, never training or tuning | CC BY 4.0 |
| [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) | Starting point for the Finder | Apache 2.0 |
| [ModernBERT-base-nli](https://huggingface.co/tasksource/ModernBERT-base-nli) | Starting point for the Checker | Apache 2.0 |
| [Qwen3.5-9B, 4-bit MLX](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit) | Writing the fictional visits and labelling all training visits, run locally | Apache 2.0 |

The visits are acted or written. No real patient records are used anywhere. The sample visits in `data/samples.json` are fictional and were written for the demo.
