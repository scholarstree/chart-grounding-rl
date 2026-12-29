# Chart Grounding RL

**Verifiable chart reading with reinforcement learning and pixel-mask verification (`Qwen3.5-4B`).**

This repository trains a 4B open-weight vision-language model (`unsloth/Qwen3.5-4B`) to output `[0, 1000]^4` bounding boxes for the chart elements it reads before writing a short calculation and final answer. At inference time, a deterministic CPU pixel mask erases the cited bars and attached ink-cluster labels to verify whether the prediction depends on those pixels.

See [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) for full details on data preparation, reward math, pixel-mask flagging rules, split-level risk-coverage curves, and debugging notes. Pre-trained LoRA weights are hosted on Hugging Face at [`mundasuto/qwen3.5-4b-chart-grounding-rl`](https://huggingface.co/mundasuto/qwen3.5-4b-chart-grounding-rl).

![Two-stage TwSG-GRPO training and counterfactual pixel-mask pipeline](docs/assets/twsg_grpo_pipeline.svg)

---

## Background

Three published findings motivate this setup:

1. **Chart errors and overconfidence** (*ChartAgent*, ACL 2026, `arXiv:2510.04514`; *Financial VLM Confidence Calibration*, ACM ICAIF 2026, `arXiv:2608.06532`): Stock open-weight VLMs average ~60.8% on `FinChart-Bench` and report verbal confidence above `0.80` on nearly 90% of wrong answers.
2. **Single-pass grounding with replay** (*Think with Structured Grounding*, `arXiv:2608.22429`): Predicting `<grounding>` coordinates in one forward pass via cold-start SFT followed by perceptual GRPO avoids multi-turn cropping overhead, and mixing 15% visual-table/document replay prevents forgetting on table reading.
3. **Separating grounded reasoning from lucky guesses** (*ViEBench*, EMNLP Findings 2026): Decomposing predictions at `IoU >= 0.5` into `G+A+` (right region, right answer), `G-A+` (wrong region, right answer), `G+A-` (right region, wrong answer), and `G-A-` (both wrong) exposes shortcut guessing.

---

## Output Format and Reward

Every response follows a three-tag XML format with integer boxes in `[0, 1000]^4` (`[x0, y0, x1, y1]`, top-left origin):

```xml
<grounding>[{"label": "Q3 2025 Revenue bar", "box": [412, 285, 458, 740]}, {"label": "Q3 2025 Operating Margin marker", "box": [428, 310, 442, 326]}]</grounding>
<think>Left axis shows Q3 2025 Revenue at $142.5M; right axis shows Operating Margin at 18.4%. 142.5 * 0.184 = 26.22.</think>
<answer>26.22</answer>
```

The GRPO reward in `train/rewards.py` runs on CPU in under 1 ms per rollout:

- **Spatial reward ($R_{\text{spatial}}$):** Hungarian bipartite match between predicted and ground-truth boxes using `0.75 * IoU + 0.25 * CenterInBox` (with a 15% box-area cap on the center term to prevent full-image boxes).
- **Accuracy reward ($R_{\text{acc}}$):** `1.0` within 1% relative numeric error, `0.5` within 5%, or `1.0` on exact match for multiple-choice and boolean questions.
- **Format and length reward ($R_{\text{fmt\_len}}$):** `+1.0` when all three XML tags parse with valid integer coordinates and `<think>` stays at or under 120 tokens, decaying linearly to `-0.5` past 220 tokens.

---

## Repository Layout

Base installation (`uv sync`) installs CPU-only dependencies. GPU training dependencies live under `[gpu]` and `scripts/runpod_bootstrap.sh`.

```text
chart-grounding-rl/
├── chart_grounding_rl/   # XML parser, coordinate normalization, shared constants
├── data_pipeline/        # Dataset streaming, Matplotlib twin synthesis, CoT distillation, pHash audit, Parquet export
├── train/                # CPU reward functions, Stage-1 SFT, Stage-2 GRPO
├── evals/                # ViEBench 4-quadrant metrics, pixel-mask probe, unified eval runner
├── baselines/            # Zero-shot Molmo3-4B and Qwen3.5-4B runners
├── hub/                  # Hugging Face upload helpers and local CPU bounding-box viewer
├── scripts/              # Cloud GPU bootstrap script
├── results/              # Evaluation JSON files written by evals/run_eval.py
└── tests/                # CPU unit tests (pytest)
```

---

## Quickstart

### 1. Local CPU Setup, Tests, and Data Bundle

```bash
export CUDA_VISIBLE_DEVICES=""
uv sync
uv run pytest
uv run python -m data_pipeline.export_bundle --build-all
```

### 2. Cloud GPU Training and Evaluation

```bash
bash scripts/runpod_bootstrap.sh

# Stage-1 Cold-Start SFT (400 rows, bf16 LoRA)
python3 train/stage1_sft.py --bundle-dir data/bundle --output-dir checkpoints/v2_stage1_sft

# Stage-2 Perceptual GRPO (150 steps, G=4, w_spatial=0.40, beta=0.04)
python3 train/stage2_perceptual_grpo.py \
  --bundle-dir data/bundle \
  --sft-adapter checkpoints/v2_stage1_sft \
  --ablation full-twsg \
  --gpu-profile 48gb \
  --max-steps 150 \
  --output-dir checkpoints/v2_stage2_twsg_grpo

# Full N=1,200 evaluation — Row 5 (TwSG-GRPO)
python3 evals/run_eval.py \
  --row-id v2_row5_qwen35_twsg_grpo \
  --model-path checkpoints/v2_stage2_twsg_grpo \
  --output-json results/v2_row5_qwen35_twsg_grpo.json \
  --verbal-confidence-prompt \
  --batch-size 12

# Full N=1,200 evaluation — Row 6 (with counterfactual pixel-mask deferral)
python3 evals/run_eval.py \
  --row-id v3_row6_qwen35_twsg_grpo_label_aware_mask \
  --model-path checkpoints/v2_stage2_twsg_grpo \
  --output-json results/v3_row6_qwen35_twsg_grpo_label_aware_mask.json \
  --verbal-confidence-prompt \
  --enable-pixel-mask-probe \
  --batch-size 8
```

> **Adapter weights:** Pre-trained `bf16` LoRA weights (`148 MB`) are published at [`mundasuto/qwen3.5-4b-chart-grounding-rl`](https://huggingface.co/mundasuto/qwen3.5-4b-chart-grounding-rl). You can also reproduce `checkpoints/v2_stage2_twsg_grpo` from scratch using the two training commands above (~2.5 hours on a 48 GB GPU).

---

## Results

All numbers below come directly from JSON files in `results/` produced by `evals/run_eval.py`. The locked `N = 1,200` evaluation suite contains `500` `FinChart-Bench` rows (`QA`, `MC`, `TF`), `500` Grounded Stress rows (`200` `RefChartQA` test, `100` `ChartX` multi-axis/finance, `100` held-out dual-axis counterfactual twin pairs = `200` images), and `200` visual-table retention rows. Train and evaluation images have zero overlap by SHA-256 and 256-bit perceptual hash (`min_observed_hamming_distance = 18`).

### 1. Open-Weight Baselines and 4B Ablations (Full `N = 1,200`)

![Locked N=1,200 benchmark comparison across open-weight baselines and 4B ablations](docs/assets/benchmark_table.svg)

*Row 6 uses the matched `--verbal-confidence-prompt`, label-aware masking, and `<answer>`-token-only logprobs (`0` accuracy regression vs. Row 5). On the `56.2%` auto-accepted subset, overall accuracy rises from `74.00%` to `76.26%` (`ConfErr` drops from `80.2%` stock / `97.1%` verbal to `45.8%`). By split, selective routing is strongest on open-ended numeric charts (`grounded_stress` AUROC `0.646`, reaching `87.6%` accepted accuracy at `50%` deferral) and tables (`table_retention` AUROC `0.638`, reaching `98.0%` at `50%` deferral), while `FinChart-Bench` AUROC is `0.460` because multiple-choice and True/False items can still repeat the same option letter by chance after masking.*

<details>
<summary>Raw markdown table and source JSON paths (results/*.json)</summary>

| Model / Method | Params | FinChart Strict / Relaxed | Paired-Twin Acc+ (100 pairs) | Grounded `G+A+` (↑) | Grounded `G-A+` (↓) | Mean IoU (↑) | Table Retention (↑) | Overall Raw Acc (↑) | Accepted Acc | `ConfErr` (↓) | JSON |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `qwen/qwen4-35b-a3b` (Zero-Shot) | 35B MoE (3B act) | **78.8% / 79.8%** | 87.0% | 28.75% | 63.75% | 0.359 | 85.5% | **80.42%** | 80.4% | 76.2% | `results/openrouter_qwen4_35b_a3b_full1200.json` |
| `qwen/qwen3.5-9b` (Zero-Shot) | 9B Dense | 66.0% / 68.2% | **91.0%** | 1.25% | 85.50% | 0.052 | 75.5% | 70.83% | 70.8% | 80.3% | `results/openrouter_qwen35_9b_full1200.json` |
| `google/gemma-4-26b-a4b-it` (Zero-Shot) | 26B MoE (4B act) | 64.2% / 64.8% | 81.0% | 0.25% | 89.25% | 0.042 | 89.0% | 73.58% | 73.6% | **31.5%** | `results/openrouter_gemma4_26b_a4b_full1200.json` |
| **Row 2**: `unsloth/Qwen3.5-4B` (Zero-Shot + Verbal) | 4B Dense | 53.2% / 54.6% | 48.0% | 0.75% | 71.75% | 0.050 | 84.5% | 62.17% | 62.2% | 80.2% | `results/v2_row2_qwen35_zeroshot_full1200.json` |
| **Row 3**: `Qwen3.5-4B` + Stage-1 CoT SFT (400 rows) | 4B LoRA | 62.0% / 64.0% | 80.0% | 39.25% | 52.25% | 0.382 | **89.5%** | 73.25% | 73.2% | 97.5% | `results/v2_row3_qwen35_stage1_sft.json` |
| **Row 4**: `Qwen3.5-4B` + Answer-Only GRPO ($R_{\text{spatial}}=0$, 150 steps) | 4B LoRA | 65.8% / 68.0% | 80.0% | 33.50% | 58.50% | 0.368 | 89.0% | 74.75% | 74.8% | 97.7% | `results/v2_row4_qwen35_answer_only_grpo.json` |
| **Row 5**: `Qwen3.5-4B-TwSG-GRPO` ($w_{\text{spatial}}=0.40$, 150 steps) | 4B LoRA | 63.4% / 65.2% | 80.0% | 41.00% | **50.75%** | **0.396** | **89.5%** | 74.00% | 74.0% | 97.1% | `results/v2_row5_qwen35_twsg_grpo.json` |
| **Row 6**: Row 5 + Label-Aware Pixel-Mask Deferral (43.8% deferred) | 4B LoRA + Probe | 63.6% / 65.6% | 80.0% | **41.25%** | **50.75%** | 0.393 | 89.0% | 74.00% | **76.3%** | **45.8%** | `results/v3_row6_qwen35_twsg_grpo_label_aware_mask.json` |

</details>

### 2. Zero-Shot Architecture Gate (`Molmo3-4B` vs. `Qwen3.5-4B`, Stratified `N = 560`)

| Model | FinChart Strict / Relaxed | Paired-Twin Acc+ | Grounded `G+A+` | Mean IoU | Table Retention | JSON |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `allenai/Molmo3-4B` (`MolmoPoint` head) | 19.2% / 20.7% | 31.3% | 0.00% | 0.027 | 73.0% | `results/row1_molmo3_zeroshot.json` |
| `unsloth/Qwen3.5-4B` (`[0, 1000]^4` tokens) | **42.9% / 44.9%** | **43.8%** | **1.02%** | **0.055** | **84.0%** | `results/row2_qwen35_zeroshot.json` |

### Summary of Findings

1. **Zero-shot open-weight VLMs rarely localize chart bars accurately:** `Qwen4-35B-A3B` reaches `28.75%` `G+A+` (`0.359` IoU), while `Qwen3.5-9B` (`1.25%`) and `Gemma-4-26B` (`0.25%`) score near zero on `IoU >= 0.5`.
2. **Answer-only GRPO degrades grounding:** Over 150 matched steps, removing $R_{\text{spatial}}$ (Row 4) drops `G+A+` from `39.25%` to `33.50%` (`-5.75` pts) and raises ungrounded correct answers `G-A+` from `52.25%` to `58.50%` (`+6.25` pts), while trading off `+2.4` pts higher raw `FinChart-Bench` accuracy than Row 5.
3. **Perceptual GRPO with 15% table replay improves grounding without table forgetting:** At 4B parameters, Row 5 reaches `41.00%` `G+A+` (`+12.25` pts above `Qwen4-35B-A3B`), `0.396` mean IoU, `89.5%` table retention, and `74.00%` overall accuracy (above `Qwen3.5-9B` at `70.83%` and `Gemma-4-26B` at `73.58%`).
4. **Pixel-mask deferral cuts confident errors and works best on open-ended numeric QA:** Row 6 cuts `ConfErr` from `80.2%` (stock) / `97.1%` (uncalibrated verbal) to `45.8%` with zero accuracy regression (`74.00%` raw, `76.26%` accepted). Selective routing reaches `0.646` AUROC on open-ended charts (`87.6%` accepted accuracy at `50%` deferral) and `0.638` on tables (`98.0%` at `50%` deferral), while `FinChart-Bench` multiple-choice/True-False items remain harder to screen (`0.460` AUROC) because option letters can still match by chance after masking. `evals/pixel_mask_probe.py` now defaults to CPU ink-cluster connected-component label masking (no OCR model required) to cover attached numeric labels on vertical, horizontal, and short floating waterfall bars.

---

## Qualitative Examples

Held-out comparisons (red = ground truth, amber = stock `Qwen3.5-4B`, green = `Qwen3.5-4B` RL):

![Waterfall bridge grounding and arithmetic comparison](docs/assets/example_waterfall_win.webp)

![Dual-axis chart grounding and counterfactual pixel-mask check](docs/assets/example_dual_axis_mask.webp)

### Sample Inference Comparison (Dual-Axis Chart Above)

**Question:** *"Using both axes, what is the implied Operating value (\$M) in Q3'21 (computed as Revenue multiplied by Operating Margin)? Round to 2 decimal places."* (Gold: **`50.03`**)

**Stock `Qwen3.5-4B` (Zero-Shot):**
```xml
<grounding>[{"label": "Q3'21", "box": [345, 290, 495, 810]}]</grounding>
<think>Revenue is about 204 and margin is 24.5%. 204 * 0.245 = 49.93.</think>
<answer>49.93</answer>
<!-- Verbal confidence: 0.99 | Box IoU: 0.04 | Result: Wrong (Confident Error) -->
```

**`Qwen3.5-4B` (RL + Mask Check):**
```xml
<grounding>[{"label": "Q3'21 Revenue bar", "box": [388, 268, 452, 830]}, {"label": "Q3'21 Operating Margin marker", "box": [412, 341, 428, 377]}]</grounding>
<think>In Q3'21, Revenue is 204.2 $M (left axis) and Operating Margin is 24.5% (right axis). 204.2 * (24.5 / 100) = 50.03.</think>
<answer>50.03</answer>
```

**Inference-time pixel-mask check** (erases both green boxes + nearby labels on CPU, then re-asks):
```json
{
  "orig_answer": "50.03",
  "masked_answer": "51.05",
  "status": "PIXEL_GROUNDED",
  "action": "AUTO_ACCEPT",
  "answer_unchanged": false
}
```

---

## Limitations

- **Dense multi-panel charts at 4B size:** On complex real-world financial slides, a small 4B model (`63.6%`) still trails a 35B model (`78.8%`). It works best as an analyst assistant that highlights the exact bars it read and flags uncertain answers for review, rather than running unattended.
- **Multiple-choice and True/False questions:** Erasing the cited bars reliably catches guesses on open-ended numeric charts (lifting accuracy from `78.4%` to `87.6%` when deferring the bottom half) and visual tables (`89.0%` to `98.0%`). On `A/B/C/D` or `True/False` questions, erasing the bar is less reliable because the model can still pick the same option by chance.
- **Extra latency when verifying:** Running the pixel-mask check requires a second pass over the masked image, roughly doubling response time (`~2.0`–`3.4 s` per chart vs. `~1.0`–`1.4 s` without verification).
- **Occasional math slips:** Even when the model boxes the exact right bars, it can still make a small subtraction or percentage mistake.

---

## License and Data Provenance

Code is licensed under **Apache-2.0**. Training data preparation supports `--apache-strict` in `data_pipeline/build_train_mix.py`. Evaluation splits (`Tizzzzy/FinChart-Bench`, `InternScience/ChartX`, `omoured/RefChartQA` test) are kept strictly out of training and verified by `data_pipeline/verify_zero_leakage.py`.
