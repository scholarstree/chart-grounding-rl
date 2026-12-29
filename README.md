# Chart Grounding RL

**Verifiable financial chart reading with reinforcement learning and inference-time pixel-mask verification (`Qwen3.5-4B`).**

[![Live Space](https://img.shields.io/badge/%F0%9F%9A%80%20Live%20Demo-HF%20ZeroGPU%20Space-FF4B4B?style=flat-square)](https://huggingface.co/spaces/mundasuto/chart-grounding-rl)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Model%20Weights-qwen3.5--4b--chart--grounding--rl-FFD21E?style=flat-square)](https://huggingface.co/mundasuto/qwen3.5-4b-chart-grounding-rl)
[![Technical Report](https://img.shields.io/badge/%F0%9F%93%84%20Technical%20Report-TECHNICAL__REPORT.md-0F172A?style=flat-square)](TECHNICAL_REPORT.md)
[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen3.5--4B-4F46E5?style=flat-square)](https://huggingface.co/unsloth/Qwen3.5-4B)
[![License](https://img.shields.io/badge/License-Apache--2.0-10B981?style=flat-square)](LICENSE)
[![Tests](https://img.shields.io/badge/CPU%20Tests-11%2F11%20Passing-059669?style=flat-square)](tests/)

Open-weight vision models often guess chart numbers without looking at the right bar—and still report `>80%` verbal confidence on most of their mistakes.

This project trains a 4B open-weight model (`unsloth/Qwen3.5-4B`) to **point before answering**: in one pass, it draws bounding boxes around the exact bars, line points, or table cells it reads, writes a short calculation, and outputs the final answer. At inference time, a lightweight CPU wrapper erases those cited bars and nearby printed numbers (`~10 ms`, no OCR model) and asks the question again—auto-accepting answers that depended on those pixels and routing likely guesses to a human.

![Training and inference verification pipeline](docs/assets/twsg_grpo_pipeline.svg)

---

## 📊 Benchmark Results (`1,200` Held-Out Charts & Tables)

Tested on `1,200` held-out examples (`500` real financial charts, `500` boxed multi-axis/bar/waterfall charts including `100` edited-value twin pairs, and `200` visual tables) with **zero image overlap** against the `2,400` training charts:

![Benchmark comparison across open-weight models and 4B training stages](docs/assets/benchmark_table.svg)

### Key Takeaways

- ✅ **Verified reading (`0.75%` → `41.25%`):** Stock open-weight models (`Qwen3.5-4B`, `Qwen3.5-9B`, `Gemma-4-26B`) score near `0%`–`1%` on getting both the **right box and right answer**. Training with a box-overlap reward lifts our 4B model to **`41.25%`**, outperforming `Qwen4-35B` (`28.75%`).
- 🎯 **Rewarding only the final answer causes shortcut guessing:** In a matched 150-step control run without the box reward (`Answer-Only`), verified reading dropped by `-5.75` points (`39.25%` → `33.50%`) while lucky guesses jumped `+6.25` points (`52.25%` → `58.50%`).
- 📑 **No table-reading drop (`89.0%`):** Mixing `15%` visual tables into training preserves table accuracy (`+4.5` points above stock `Qwen3.5-4B`).
- 🛡️ **Fewer confident errors (`80.2%` → `45.8%`):** Erasing cited pixels at inference time cuts high-confidence errors by `34.4` points and raises accuracy on auto-accepted answers from `74.0%` to **`76.3%`** overall—and up to **`87.6%`** on open-ended charts and **`98.0%`** on visual tables when deferring the bottom half.

<details>
<summary>📂 View raw evaluation numbers and source JSON files (<code>results/*.json</code>)</summary>

| Model / Stage | Size | Financial Charts (1% / 5%) | Edited-Value Pairs | Right Box + Answer (↑) | Lucky Guess (↓) | Avg Box Overlap (↑) | Table Reading (↑) | Overall All / Accepted | Confident Errors (↓) | Source JSON |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `qwen/qwen4-35b-a3b` (Zero-Shot) | 35B (3B active) | **78.8% / 79.8%** | 87.0% | 28.75% | 63.75% | 0.359 | 85.5% | **80.42%** / 80.4% | 76.2% | `results/openrouter_qwen4_35b_a3b_full1200.json` |
| `qwen/qwen3.5-9b` (Zero-Shot) | 9B | 66.0% / 68.2% | **91.0%** | 1.25% | 85.50% | 0.052 | 75.5% | 70.83% / 70.8% | 80.3% | `results/openrouter_qwen35_9b_full1200.json` |
| `google/gemma-4-26b-a4b-it` (Zero-Shot) | 26B (4B active) | 64.2% / 64.8% | 81.0% | 0.25% | 89.25% | 0.042 | 89.0% | 73.58% / 73.6% | **31.5%** | `results/openrouter_gemma4_26b_a4b_full1200.json` |
| `unsloth/Qwen3.5-4B` (Zero-Shot) | 4B | 53.2% / 54.6% | 48.0% | 0.75% | 71.75% | 0.050 | 84.5% | 62.17% / 62.2% | 80.2% | `results/v2_row2_qwen35_zeroshot_full1200.json` |
| `Qwen3.5-4B` + Stage-1 Warm-Up (`400` rows) | 4B Adapter | 62.0% / 64.0% | 80.0% | 39.25% | 52.25% | 0.382 | **89.5%** | 73.25% / 73.2% | 97.5% | `results/v2_row3_qwen35_stage1_sft.json` |
| `Qwen3.5-4B` + Answer-Only RL (`150` steps) | 4B Adapter | 65.8% / 68.0% | 80.0% | 33.50% | 58.50% | 0.368 | 89.0% | 74.75% / 74.8% | 97.7% | `results/v2_row4_qwen35_answer_only_grpo.json` |
| `Qwen3.5-4B` + Box-Grounded RL (`150` steps) | 4B Adapter | 63.4% / 65.2% | 80.0% | 41.00% | **50.75%** | **0.396** | **89.5%** | 74.00% / 74.0% | 97.1% | `results/v2_row5_qwen35_twsg_grpo.json` |
| **`Qwen3.5-4B` + RL + Pixel-Mask Check** | 4B + Wrapper | 63.6% / 65.6% | 80.0% | **41.25%** | **50.75%** | 0.393 | 89.0% | 74.00% / **76.3%** | **45.8%** | `results/v3_row6_qwen35_twsg_grpo_label_aware_mask.json` |

</details>

---

## 🔍 Visual & Inference Examples

Held-out test charts (🟥 red = true bar, 🟧 amber = stock `Qwen3.5-4B`, 🟩 green = trained `Qwen3.5-4B`):

![Waterfall bridge grounding and arithmetic comparison](docs/assets/example_waterfall_win.webp)

![Dual-axis chart grounding and pixel-mask verification](docs/assets/example_dual_axis_mask.webp)

### Side-by-Side Sample Output (Dual-Axis Chart Above)

**Question:** *"Using both axes, what is the implied Operating value (\$M) in Q3'21 (computed as Revenue multiplied by Operating Margin)? Round to 2 decimal places."* (True answer: **`50.03`**)

**❌ Stock `Qwen3.5-4B` (Zero-Shot):**
```xml
<grounding>[{"label": "Q3'21", "box": [345, 290, 495, 810]}]</grounding>
<think>Revenue is about 204 and margin is 24.5%. 204 * 0.245 = 49.93.</think>
<answer>49.93</answer>
<!-- Self-reported verbal confidence: 0.99 | Box overlap: 0.04 | Wrong -->
```

**✅ Trained `Qwen3.5-4B` (RL + Mask Check):**
```xml
<grounding>[{"label": "Q3'21 Revenue bar", "box": [388, 268, 452, 830]}, {"label": "Q3'21 Operating Margin marker", "box": [412, 341, 428, 377]}]</grounding>
<think>In Q3'21, Revenue is 204.2 $M (left axis) and Operating Margin is 24.5% (right axis). 204.2 * (24.5 / 100) = 50.03.</think>
<answer>50.03</answer>
```

**🛡️ Inference-Time Pixel-Mask Verdict** (erases both green boxes + nearby printed numbers on CPU, then re-asks):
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

## ⚙️ How It Works

### 1. Single-Pass Structured Output
Every response uses three XML tags with integer box coordinates on a `0–1000` grid (`[x0, y0, x1, y1]`, top-left origin, resolution-independent):
- `<grounding>` — JSON list of boxes marking the exact bars, points, or table cells read.
- `<think>` — short arithmetic step (`≤ 120` tokens).
- `<answer>` — final number, category, or boolean.

### 2. Three-Part CPU Reward (`<1 ms` per Try, Zero LLM Judges)
During reinforcement learning (`train/rewards.py`), the model generates 4 tries per chart and gets scored on CPU:
- **Box accuracy (`0.40` weight):** One-to-one box overlap (`75%` area overlap + `25%` center-inside-true-bar bonus to guide thin bars, capped at `15%` box area so oversized boxes get no bonus).
- **Answer accuracy (`1.00` weight):** `1.0` within `1%` numeric tolerance, `0.5` within `5%`, or `1.0` on exact match for multiple-choice and True/False.
- **Format & brevity (`0.25` weight):** `+1.0` when all three tags and coordinates are valid and `<think>` stays under `120` tokens (penalizing rambling past `220` tokens).

### 3. Inference-Time Pixel-Mask Check
Instead of asking the model how confident it feels, `evals/pixel_mask_probe.py` erases the cited `<grounding>` boxes plus adjacent dark-ink number clusters (`~6–13 ms` CPU, pure NumPy/SciPy) and re-asks the question:
- **Answer changes (or `<answer>` token probability drops by `≥ 0.12`):** The model relied on those pixels → **`AUTO_ACCEPT`**.
- **Answer stays identical without losing probability:** Likely a guess → **`DEFER_TO_ANALYST`**.

---

## 🚀 Quickstart

### 1. Local CPU Setup, Unit Tests, and Dataset Bundle

Base `uv sync` installs lightweight CPU packages only (zero GPU or CUDA packages required locally):

```bash
export CUDA_VISIBLE_DEVICES=""
uv sync
uv run pytest
uv run python -m data_pipeline.export_bundle --build-all
```

### 2. Cloud GPU Training and Evaluation (`48 GB` GPU)

Pre-trained adapter weights (`148 MB`) are available at [`mundasuto/qwen3.5-4b-chart-grounding-rl`](https://huggingface.co/mundasuto/qwen3.5-4b-chart-grounding-rl). To train or evaluate from scratch (~2.5 hours total on an `L40S` or `A40`, `~$5.47` total cloud GPU spend):

```bash
bash scripts/runpod_bootstrap.sh

# Stage 1: Supervised warm-up (400 boxed examples, ~12 mins)
python3 train/stage1_sft.py --bundle-dir data/bundle --output-dir checkpoints/v2_stage1_sft

# Stage 2: Reinforcement learning with box + answer rewards (150 steps, ~1.8 hrs)
python3 train/stage2_perceptual_grpo.py \
  --bundle-dir data/bundle \
  --sft-adapter checkpoints/v2_stage1_sft \
  --ablation full-twsg \
  --gpu-profile 48gb \
  --max-steps 150 \
  --output-dir checkpoints/v2_stage2_twsg_grpo

# Evaluate full 1,200-test suite (single-pass)
python3 evals/run_eval.py \
  --row-id v2_row5_qwen35_twsg_grpo \
  --model-path checkpoints/v2_stage2_twsg_grpo \
  --output-json results/v2_row5_qwen35_twsg_grpo.json \
  --verbal-confidence-prompt \
  --batch-size 12

# Evaluate full 1,200-test suite with inference-time pixel-mask verification
python3 evals/run_eval.py \
  --row-id v3_row6_qwen35_twsg_grpo_label_aware_mask \
  --model-path checkpoints/v2_stage2_twsg_grpo \
  --output-json results/v3_row6_qwen35_twsg_grpo_label_aware_mask.json \
  --verbal-confidence-prompt \
  --enable-pixel-mask-probe \
  --batch-size 8
```

---

## 🗂️ Repository Structure

```text
chart-grounding-rl/
├── chart_grounding_rl/   # XML parser, 0–1000 box math, shared prompts
├── data_pipeline/        # Dataset streaming, Matplotlib twin charts, duplicate checks, Parquet bundle
├── train/                # CPU reward functions, Stage-1 warm-up, Stage-2 RL trainer
├── evals/                # 4-quadrant grounding scorer, CPU ink-cluster pixel masker, eval runner
├── baselines/            # Zero-shot Molmo3-4B and Qwen3.5-4B evaluation scripts
├── hub/                  # Hugging Face upload script and local CPU box viewer
├── space/                # Live Hugging Face ZeroGPU Gradio app (app.py + examples)
├── results/              # Tracked evaluation JSONs backing every reported number
└── tests/                # 11 CPU unit tests (pytest)
```

For full methodology, exact flagging equations, per-split deferral curves, and the four bugs caught during training, see **[TECHNICAL_REPORT.md](TECHNICAL_REPORT.md)**.

---

## ⚠️ Limitations

- **Dense multi-panel charts at 4B size:** On complex real-world financial slides, a small 4B model (`63.6%`) still trails a 35B model (`78.8%`). It works best as an analyst assistant that highlights the exact bars it read and flags uncertain answers for review, rather than running unattended.
- **Multiple-choice and True/False questions:** Erasing cited bars reliably catches guesses on open-ended numeric charts (lifting accuracy from `78.4%` to `87.6%` when deferring the bottom half) and visual tables (`89.0%` to `98.0%`). On `A/B/C/D` or `True/False` questions, erasing the bar is less reliable because the model can still pick the same option by chance.
- **Extra latency when verifying:** Running the pixel-mask check requires a second pass over the masked image, roughly doubling response time (`~2.0`–`3.4 s` per chart vs. `~1.0`–`1.4 s` without verification).
- **Occasional math slips:** Even when the model boxes the exact right bars, it can still make a small subtraction or percentage mistake.
- **Single-image input per query:** Training examples and `<grounding>` boxes (`[x0, y0, x1, y1]`) assume one chart or table image per prompt (no `image_id` index), and the pixel-mask wrapper masks one image at a time. Comparing values across two separate charts requires querying each chart individually or stitching them onto one canvas.

---

## 📚 References & License

Builds on findings from *ChartAgent & FinChart-Bench* (`arXiv:2510.04514`, ACL 2026), *Financial VLM Confidence Calibration* (`arXiv:2608.06532`, ACM ICAIF 2026), *Think with Structured Grounding* (`arXiv:2608.22429`), and *ViEBench* (EMNLP Findings 2026).

Code is released under **[Apache-2.0](LICENSE)**. Held-out evaluation sets (`FinChart-Bench`, `ChartX`, `RefChartQA` test) are strictly excluded from training and verified for zero overlap via SHA-256 and 256-bit perceptual hashing.

---

## 📝 Citation

If you use this code, evaluation setup, or adapter in your research, please cite:

```bibtex
@misc{chartgroundingrl2026,
  title  = {Chart Grounding RL: Verifiable Financial Chart Reading with Reinforcement Learning and Pixel-Mask Verification},
  author = {Chart Grounding RL Contributors},
  year   = {2026},
  url    = {https://github.com/scholarstree/chart-grounding-rl}
}
```
