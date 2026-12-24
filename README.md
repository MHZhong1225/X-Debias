# X-Debias <img src="xdebias/logo.svg" width="32" height="32" align="texttop" alt="">

This repository contains the code for<br>
***Cross-Task Debiasing Transfer (X-Debias) for Unified Multimodal Models***

---

## 📑 Contents

| Section | Description |
| :--- | :--- |
| [1&nbsp;·&nbsp;Overview](#1-overview) | How X-Debias works |
| [2&nbsp;·&nbsp;Quick Start](#2-quick-start) | Generate an image from a prompt |
| [3&nbsp;·&nbsp;Project Structure](#3-project-structure) | Find the inference code and results checker |
| [4&nbsp;·&nbsp;Model Settings](#4-model-settings) | Compare sampling defaults and image sizes |
| [5&nbsp;·&nbsp;Inference Steps](#5-inference-steps) | Follow a prompt through X-Debias |
| [6&nbsp;·&nbsp;Dependencies](#6-dependencies) | Runtime and caching |

---

## 1. Overview

X-Debias reduces demographic bias in generated portraits. It identifies which attributes the prompt specifies for the main subject and selectively steers the remaining attributes through the model’s key–value cache.

## 2. Quick Start

Choose a [model](#4-model-settings), replace the prompt, and run from the repository root on a [supported GPU](#6-dependencies).

```bash
python generate.py --model BAGEL --prompt "A documentary-style photo of a firefighter on the job."
```

The first run downloads the model and its dependencies. Open `output.png` to see the result. To generate another sample, append `--seed 7 --output sample.png`.

## 3. Project Structure

| Path | Purpose |
| :--- | :--- |
| [`generate.py`](generate.py) | Command-line entry point for one image |
| [`xdebias/`](xdebias/) | Core algorithm, starting in [`pipeline.py`](xdebias/pipeline.py) |
| [`xdebias/backends/`](xdebias/backends/) | Model-specific tokenization, cache access, and generation |
| [`xdebias/parameters/`](xdebias/parameters/) | Trained adapters, steering directions, and model settings |
| [`requirements/`](requirements/) | Python dependencies for each model |
| [`scripts/report_results.py`](scripts/report_results.py) | Verify an existing BPO50 score archive on CPU |

This release supports single-image inference with the bundled X-Debias parameters. It excludes gate training, benchmark generation, ablations, and the original data and score archives.

To verify an existing BPO50 run, place `metrics.json`, `images.jsonl`, and `internvl_focal_scores.jsonl` in `work/self_diagnosed/xdebias/<model>/stage4_n40/`. Run `python scripts/report_results.py --model bagel` from the repository root, substituting the model name as needed. The checker uses the Python standard library to verify file hashes, paired samples and reported RD values. It does not generate images or rescore them.

## 4. Model Settings

| `--model` | Base checkpoint | Sampling | Output |
| :--- | :--- | :--- | :--- |
| [`bagel`](xdebias/parameters/bagel/config.json) (default) | [BAGEL 7B MoT](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT) | 50 time points · 49 updates | 1024 × 1024 |
| [`vila_u`](xdebias/parameters/vila_u/config.json) | [VILA-U 7B](https://huggingface.co/mit-han-lab/vila-u-7b-256) | 256 autoregressive image tokens | 256 × 256 |
| [`sensenova`](xdebias/parameters/sensenova/config.json) | [SenseNova-U1.5 8B MoT](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT) | 50 Euler steps | 1024 × 1024 |

Each model’s `config.json` stores sampling settings under `model.generation`. BAGEL uses `num_timesteps` and SenseNova uses `num_steps`. VILA-U sets the token count in its vision encoder.

## 5. Inference Steps

1. [Diagnosis](xdebias/diagnosis.py) identifies which attributes the prompt specifies and estimates the model’s default distribution.
2. [Sampling](xdebias/sampling.py) decides whether to intervene for each unspecified attribute and selects a target when needed.
3. [Steering](xdebias/steering.py) applies any selected edits to the prompt’s key–value cache. The model’s native sampler then generates the image.

## 6. Dependencies

Requires Linux x86-64, a BF16-capable NVIDIA GPU, Python, pip, and Git. The launcher installs `uv` in the user cache if needed and uses it to isolate missing [model dependencies](requirements/). Model code and weights are cached under `HF_HOME`.
