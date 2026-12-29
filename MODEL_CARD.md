---
license: apache-2.0
base_model: unsloth/Qwen3.5-4B
tags:
  - vision-language
  - chart-qa
  - visual-grounding
  - grpo
  - lora
library_name: peft
---

# Qwen3.5-4B-TwSG-GRPO

A `bf16` LoRA adapter for `unsloth/Qwen3.5-4B` trained with two-stage structured visual grounding (Stage-1 SFT followed by Stage-2 perceptual GRPO with 15% visual-table replay) for financial and multi-axis chart QA.

## Model Details

- **Base model:** `unsloth/Qwen3.5-4B` (Apache-2.0)
- **Adapter:** `bf16` LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.0`, vision and language attention + MLP layers; 38.76M trainable parameters / 0.85%)
- **Loading:** Load in `bf16` (`load_in_4bit=False`, `load_in_16bit=True`, `fast_inference=False`) for hybrid Gated DeltaNet layers.
- **Output format:** `<grounding>[{"label": "...", "box": [x0, y0, x1, y1]}]</grounding>\n<think>...</think>\n<answer>...</answer>` with integer coordinates in `[0, 1000]^4`.
- **Weights:** `checkpoints/v2_stage2_twsg_grpo/adapter_model.safetensors`

## Training Data and Leakage Check

- **Stage-1 SFT (`sft_400.parquet`, 400 rows, 3 epochs):**
  - 220 `RefChartQA` train rows with ground-truth boxes (189/220 upgraded with verified step-by-step `<think>` traces)
  - 120 programmatic Matplotlib counterfactual dual-axis, waterfall, and 6.5pt footnote twin charts
  - 60 balanced table-replay rows (30 DocVQA + 30 synthetic financial tables)
- **Stage-2 GRPO (`grpo_2000.parquet`, 2,000 rows, 150 steps, `G=4`, `beta=0.04`, `w_spatial=0.40`, `w_acc=1.00`, `w_fmt_len=0.25`):**
  - 55% `RefChartQA` train, 30% programmatic counterfactual twins, 15% table/document replay
- **Zero-leakage check:** 256-bit perceptual hash and SHA-256 check across all 2,400 training images vs. 1,200 evaluation images (`0` collisions, `min_observed_hamming_distance = 18`).

## Evaluation Results (Full `N = 1,200` Locked Suite)

Measured on `500` `FinChart-Bench` + `500` Grounded Stress (`200` `RefChartQA` test, `100` `ChartX`, `100` twin pairs) + `200` Table Retention:

| Model / Method | FinChart Strict / Relaxed | Paired-Twin Acc+ | Grounded `G+A+` | Grounded `G-A+` | Mean IoU | Table Retention | Overall Raw Acc | Accepted Acc | `ConfErr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen/qwen4-35b-a3b` (Zero-Shot) | 78.8% / 79.8% | 87.0% | 28.75% | 63.75% | 0.359 | 85.5% | 80.42% | 80.4% | 76.2% |
| `qwen/qwen3.5-9b` (Zero-Shot) | 66.0% / 68.2% | 91.0% | 1.25% | 85.50% | 0.052 | 75.5% | 70.83% | 70.8% | 80.3% |
| `google/gemma-4-26b-a4b-it` (Zero-Shot) | 64.2% / 64.8% | 81.0% | 0.25% | 89.25% | 0.042 | 89.0% | 73.58% | 73.6% | 31.6% |
| `unsloth/Qwen3.5-4B` (Zero-Shot) | 53.2% / 54.6% | 48.0% | 0.75% | 71.75% | 0.050 | 84.5% | 62.17% | 62.2% | 80.2% |
| `Qwen3.5-4B` + Stage-1 SFT | 62.0% / 64.0% | 80.0% | 39.25% | 52.25% | 0.382 | 89.5% | 73.25% | 73.3% | 97.5% |
| `Qwen3.5-4B` + Answer-Only GRPO (150 steps) | 65.8% / 68.0% | 80.0% | 33.50% | 58.50% | 0.368 | 89.0% | 74.75% | 74.8% | 97.7% |
| **`Qwen3.5-4B-TwSG-GRPO` (150 steps)** | **63.4% / 65.2%** | **80.0%** | **41.00%** | **50.75%** | **0.396** | **89.5%** | **74.00%** | **74.0%** | 97.1% |
| **+ Label-Aware Pixel-Mask Deferral (43.8% deferred)** | **63.6% / 65.6%** | **80.0%** | **41.25%** | **50.75%** | 0.393 | 89.0% | **74.00%** | **76.3%** | **45.8%** |

## Limitations

- Designed for human-in-the-loop review with visual bounding-box evidence, not unattended execution.
- Dense real-world earnings slides remain harder for a 4B model than for a 35B MoE model (`63.4%` vs `78.8%` on `FinChart-Bench`).
- Counterfactual pixel-mask deferral adds a second forward pass (~2x latency) and works best on open-ended numeric charts (`0.646` AUROC, `87.6%` accepted accuracy at 50% deferral) and visual tables (`0.638` AUROC, `98.0%` at 50% deferral); on multiple-choice and True/False `FinChart-Bench` items, AUROC is `0.460` because a model can still pick the same option letter by chance after the cited bar is erased.
