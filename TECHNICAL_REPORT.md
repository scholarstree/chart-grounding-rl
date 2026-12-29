# Technical Report: Verifiable Chart Grounding and Pixel-Mask Calibration (`chart-grounding-rl`)

**Model:** [`mundasuto/qwen3.5-4b-chart-grounding-rl`](https://huggingface.co/mundasuto/qwen3.5-4b-chart-grounding-rl) (`Qwen3.5-4B` `bf16` LoRA, `38.76M` trainable parameters / `0.85%` of total weights)  
**Evaluation Suite:** `1,200` locked held-out charts and visual tables (`0` image overlap with training)  
**Total Cloud GPU Spend:** `$5.47` across all architecture checks, training runs, and full evaluations  

---

## 1. Executive Summary

Open-weight vision-language models can often answer simple chart questions, yet fail in two ways that make them unsafe for financial or analytical workflows:

1. **They guess without reading the right pixels.** Even large 9B–35B models frequently return the right number while pointing at the wrong bar, or drift when a chart uses two separate vertical axes (for example, dollars on the left and percentage margins on the right).
2. **They sound confident when they are wrong.** Asking a vision model to type its own confidence score produces scores above `80%` on roughly `80%`–`90%` of its wrong answers.

This project trains a small **4-billion-parameter** open-weight model (`unsloth/Qwen3.5-4B`) to:

- **Point before answering:** In a single pass, draw tight integer bounding boxes (`[0, 1000]^4`) around the exact bars, line markers, or table cells it reads, write a short calculation, and give the final answer.
- **Keep table reading intact:** Mix `15%` visual-table and document examples into training so chart reinforcement learning does not degrade general table reading.
- **Verify answers at inference time without trusting verbal confidence:** Erase the exact bars and nearby printed numbers the model pointed at, re-run the question, and check whether the model's answer or internal token probability drops. If the answer stays identical even after its own evidence is erased, flag it for human review.

### Headline Outcomes (`N = 1,200` Locked Evaluation Suite)

| Finding | Stock `Qwen3.5-4B` | Trained `Qwen3.5-4B` (RL + Mask Check) | Largest Baseline (`Qwen4-35B-A3B`) |
| :--- | :---: | :---: | :---: |
| **Financial Charts (`FinChart-Bench`, 500)** | `53.2%` / `54.6%` | **`63.6%` / `65.6%`** (`+10.4` pts) | `78.8%` / `79.8%` |
| **Verified Reading (`Right box + answer`, 500)** | `0.75%` | **`41.25%`** (`55×` higher) | `28.75%` |
| **Lucky Guesses (`Wrong box + right answer` ↓)** | `71.75%` | **`50.75%`** (`-21.0` pts) | `63.75%` |
| **Average Box Overlap (`Mean IoU`, 0–1)** | `0.050` | **`0.393`** (`7.9×` higher) | `0.359` |
| **Edited-Value Pairs (`100` twin pairs)** | `48.0%` | **`80.0%`** (`+32.0` pts) | `87.0%` |
| **Table Reading (`200` visual tables)** | `84.5%` | **`89.0%`** (`+4.5` pts, no forgetting) | `85.5%` |
| **Overall Accuracy (`1,200` tests — All / Auto-accepted)** | `62.17%` / `62.2%` | **`74.00%` / `76.3%`** | `80.42%` / `80.4%` |
| **Confident Errors (`≥80%` conf when wrong ↓)** | `80.2%` | **`45.8%`** (`-34.4` pts) | `76.2%` |

---

## 2. The Problem

Suppose an analyst asks a vision model: *"What is Q3'21 Revenue multiplied by Operating Margin?"* on a dual-axis chart where bars show Revenue (`$204.2M`, left axis) and a line shows Operating Margin (`24.5%`, right axis).

Three failure modes show up repeatedly in stock models:

1. **Axis and bar confusion:** The model reads the height of a bar against the wrong vertical axis, or reads a neighboring quarter's bar.
2. **Lucky guessing (shortcut reading):** On familiar public charts, a model can sometimes guess the right answer from surrounding text or rough visual priors without actually locating the target bar. If the chart's underlying numbers change next quarter, a shortcut guesser silently breaks.
3. **Silent overconfidence:** When asked *"How confident are you (0 to 1)?"*, stock models routinely answer `0.95` or `0.99` even when they misread the chart or botched the arithmetic.

A useful system for analytical review needs two properties: **verifiable visual evidence** (show me the exact bars you read) and **causal checking** (prove your answer actually depended on those pixels).

---

## 3. Prior Work This Builds On

This codebase combines four ideas from recent chart-understanding and calibration research:

1. **ChartAgent & FinChart-Bench** (*arXiv:2510.04514*, ACL 2026) — Built `FinChart-Bench`, showing that stock open-weight vision models average around `60.8%` on real financial charts. We use `500` stratified rows from its held-out test split as our primary financial benchmark (never trained on).
2. **Financial VLM Confidence Calibration** (*arXiv:2608.06532*, ACM ICAIF 2026) — Documented that vision models report verbal confidence above `0.80` on nearly `90%` of their wrong financial chart answers. This motivated measuring high-confidence errors (`ConfErr`) and replacing verbal self-rating with a pixel-erasure check.
3. **Think with Structured Grounding (`TwSG`)** (*arXiv:2608.22429*) — Showed that multi-turn image-cropping agents burn excessive tokens and latency, whereas training a model to emit box coordinates in one forward pass (via short supervised fine-tuning followed by reinforcement learning with `15%` table replay) improves chart reasoning without breaking table reading.
4. **ViEBench** (EMNLP Findings 2026) — Split chart accuracy into four outcomes using a `0.5` box-overlap threshold:
   - **`G+A+` (Verified Reading):** Right box **and** right answer.
   - **`G-A+` (Lucky Guess):** Wrong or missing box, yet right answer.
   - **`G+A-` (Reading/Math Slip):** Right box, wrong calculation.
   - **`G-A-` (Total Miss):** Wrong box and wrong answer.

---

## 4. Data Pipeline and Zero-Leakage Audit

All data preparation, chart rendering, duplicate checking, and packaging runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) and packs into portable `.parquet` files (`880.8 MB` total, including the full `7,019`-row `FinChart-Bench` local cache). Every image is resized so its longest side is at most `768 px`.

### 4.1 Training Set (`2,400` Examples Total)

Training is split into **`400` examples for Stage-1 supervised fine-tuning** (`sft_400.parquet`, `14.1 MB`) and **`2,000` examples for Stage-2 reinforcement learning** (`grpo_2000.parquet`, `110.3 MB`), keeping a consistent `55% / 30% / 15%` domain mix:

- **55% Real Boxed Charts (`1,320` rows from `omoured/RefChartQA` `train` split):** Multi-bar, stacked-bar, and line-comparison numeric questions with ground-truth bounding boxes rescaled to `[0, 1000]^4`. For the `220` `RefChartQA` rows in Stage-1 SFT, `189/220` were upgraded with verified step-by-step `<think>` reasoning traces (`data_pipeline/distill_sft_cot.py`) so the model keeps multi-step arithmetic intact. (A `--apache-strict` flag in `data_pipeline/build_train_mix.py` allows swapping `RefChartQA` out for purely permissive synthetic charts when strict Apache-2.0 data provenance is required.)
- **30% Programmatic Counterfactual Chart Twins (`720` rows = `360` pairs via `data_pipeline/synth_matplotlib_twins.py`):** Headless CPU Matplotlib charts covering dual-axis bar+line layouts, floating waterfall bridges, and `6.5pt` footnote adjustments. Because Matplotlib renders every shape programmatically, `artist.get_window_extent()` gives mathematically exact pixel bounding boxes with zero annotation noise. Every chart is generated as a **twin pair** (`Chart A` and `Chart B` — identical layout and question, different target bar value) to test genuine visual reading.
- **15% Visual-Table & Document Replay (`360` rows):** Balanced mix of real document VQA (`DocVQA`) and programmatic financial tables with cell-level boxes (`30` DocVQA + `30` synthetic tables in Stage-1 SFT) to prevent table-reading forgetting during chart RL.

### 4.2 Locked Held-Out Evaluation Suite (`1,200` Examples)

| Evaluation Split | File | Rows | Contents |
| :--- | :--- | :---: | :--- |
| **Financial Charts** | `eval_finchart.parquet` | `500` | Stratified slice of `Tizzzzy/FinChart-Bench` (`QA`, `MC`, `TF`) |
| **Verified Reading & Twins** | `eval_grounded_stress.parquet` | `500` | `200` `RefChartQA` test + `100` `ChartX` multi-axis/finance + `100` held-out counterfactual twin pairs (`200` charts) |
| **Table Reading** | `eval_table_retention.parquet` | `200` | Held-out visual financial tables and document OCR checks |

### 4.3 Zero-Leakage Guarantee

Before any GPU training began, `data_pipeline/verify_zero_leakage.py` checked all `2,400` training images against all `1,200` evaluation images using both exact `SHA-256` file hashes and 256-bit perceptual hashes (`pHash`, which catches resized or re-compressed copies):

- **Exact `SHA-256` collisions:** `0`
- **Near-duplicate `pHash` collisions (threshold `≤ 10` bits):** `0`
- **Closest observed perceptual distance between any train and eval image:** `18` bits

---

## 5. Architecture Choice and LoRA Setup

![Two-stage training and counterfactual pixel-mask pipeline](docs/assets/twsg_grpo_pipeline.svg)

### 5.1 Pre-Training Architecture Gate (`Molmo3-4B` vs. `Qwen3.5-4B`)

Before investing in reinforcement learning, we benchmarked two 4B open-weight vision models zero-shot on a `560`-row stratified slice (`results/row1_molmo3_zeroshot.json` vs. `results/row2_qwen35_zeroshot.json`):

| Model | Pointing Mechanism | Financial Charts (1% / 5%) | Edited-Value Pairs | Verified Reading (`G+A+`) | Avg Box Overlap | Table Reading |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `allenai/Molmo3-4B` | Separate patch pointing head (`MolmoPoint`) | `19.2%` / `20.7%` | `31.3%` | `0.00%` | `0.027` | `73.0%` |
| **`unsloth/Qwen3.5-4B`** | **Native `[0, 1000]^4` coordinate tokens** | **`42.9%` / `44.9%`** | **`43.8%`** | **`1.02%`** | **`0.055`** | **`84.0%`** |

`Qwen3.5-4B` won on every metric and emits box coordinates as ordinary text tokens under an Apache-2.0 license, allowing one unified reinforcement learning loop to optimize both box placement and arithmetic together.

### 5.2 Adapter Placement and Precision Rule

Because `Qwen3.5-4B` uses hybrid Gated DeltaNet and standard attention layers, loading in 4-bit or with vLLM fast-inference kernels can trigger kernel instability during RL rollouts. All training and local evaluation therefore loads in **`bf16`** (`load_in_4bit=False`, `load_in_16bit=True`, `fast_inference=False`) with a lightweight **LoRA adapter** (`r=16`, `lora_alpha=32`, `lora_dropout=0.0`):

- **What is trained:** Low-rank adapter matrices (`38.76M` parameters, `0.85%` of the model) attached to both **vision encoder** and **language model** attention and feed-forward (MLP) layers.
- **What stays frozen:** All base model weights (`99.15%`). The final saved adapter (`checkpoints/v2_stage2_twsg_grpo/adapter_model.safetensors`) is only `148 MB`.

---

## 6. Output Contract and Verifiable Reward Functions

### 6.1 Three-Tag Single-Pass Output Contract

Every answer follows a strict three-tag XML layout with integer boxes normalized to `[0, 1000]^4` (`[x0, y0, x1, y1]`, top-left origin, so coordinates stay independent of image resolution):

```xml
<grounding>[{"label": "Q3'21 Revenue bar", "box": [388, 268, 452, 830]}, {"label": "Q3'21 Operating Margin marker", "box": [412, 341, 428, 377]}]</grounding>
<think>In Q3'21, Revenue is 204.2 $M (left axis) and Operating Margin is 24.5% (right axis). 204.2 * (24.5 / 100) = 50.03.</think>
<answer>50.03</answer>
```

### 6.2 Three-Part CPU Reward (`train/rewards.py`, `<1 ms` per Rollout)

During Stage-2 reinforcement learning, each candidate answer is graded deterministically on CPU with zero external LLM judge calls:

1. **Box Accuracy Reward ($R_{\text{spatial}}$, weight `0.40`):**
   Matches predicted boxes to ground-truth boxes using optimal one-to-one assignment (Hungarian matching). Each matched pair scores:
   $$R_{\text{pair}} = 0.75 \cdot \text{IoU} + 0.25 \cdot \mathbb{I}(\text{predicted center inside true box})$$
   - *Why add the center-in-box term?* On thin 6-pixel chart bars, pure box overlap (`IoU`) starts at `0.0` if the model is off by even 7 pixels, giving zero learning signal early in RL. The center-in-box term provides a smooth breadcrumb toward the bar.
   - *Anti-cheating guard:* Any predicted box covering more than `15%` of the image gets `0` on the center-in-box term so the model cannot game it by drawing a giant box over the whole chart.
2. **Answer Accuracy Reward ($R_{\text{acc}}$, weight `1.00`):**
   - Numeric questions: `1.0` if within `1%` relative error, `0.5` if within `5%`, `0.0` otherwise.
   - Multiple-choice / True-False questions: `1.0` on normalized exact match, `0.0` otherwise.
3. **Format and Anti-Rambling Reward ($R_{\text{fmt\_len}}$, weight `0.25`):**
   - `+1.0` if all three XML tags parse cleanly with valid coordinates (`0 <= x0 < x1 <= 1000`, `0 <= y0 < y1 <= 1000`) and `<think>` stays at or under `120` tokens.
   - Decays linearly down to `-0.5` past `220` tokens, preventing reinforcement learning from inflating response length.

---

## 7. Two-Stage Training Recipe

1. **Stage 1 — Cold-Start Supervised Fine-Tuning (`train/stage1_sft.py`):**
   - Data: `400` verified examples (`sft_400.parquet`), `3` epochs, learning rate `1.5e-4`, effective batch size `8` (`batch_size=2`, `grad_accum=4`).
   - Goal: Teach the exact `<grounding><think><answer>` format and clean `[0, 1000]^4` coordinate predictions while keeping step-by-step arithmetic intact.
   - Wall-clock time: `~12` minutes on one 48 GB GPU (`L40S`).
2. **Stage 2 — Perceptual Group Relative Policy Optimization (`train/stage2_perceptual_grpo.py`):**
   - Data: `2,000` examples (`grpo_2000.parquet`, including `15%` table replay), `150` steps, `G = 4` candidate rollouts per prompt, KL penalty `beta = 0.04`, `768×768` max pixels.
   - **Controlled Ablation:** We ran two matched 150-step RL runs starting from the exact same Stage-1 checkpoint:
     - **Answer-Only Control:** `w_spatial = 0.0` (rewards final answer and format only).
     - **Full Perceptual RL:** `w_spatial = 0.40`, `w_acc = 1.00`, `w_fmt_len = 0.25`.
   - Wall-clock time: `~1.8` hours per 150-step run on an `L40S`.

---

## 8. Counterfactual Pixel-Mask Verification & Ink-Cluster Masking

Instead of asking the model to rate its own confidence in words, we test whether its answer **causally depends on the pixels it pointed at** (`evals/pixel_mask_probe.py`).

### 8.1 Two-Pass Inference Check

1. **Pass 1 (Original Chart):** Run the model on the original chart image $I$. Extract the `<grounding>` boxes, the `<answer>` text, and the model's internal token probability `p_orig` averaged strictly over the `<answer>` tokens.
2. **Erase Cited Evidence (`I_masked`):** Replace the cited boxes—plus any attached printed data labels—with `90%` clean canvas background + `10%` heavy Gaussian blur (`radius = 14`).
3. **Pass 2 (Masked Chart):** Ask the exact same question on $I_{\text{masked}}$, recording the new `<answer>` and its `<answer>`-token probability `p_mask`.

> **Availability at inference time:** Token probabilities (`logprobs`) do **not** require a third forward pass. In local PyTorch/Unsloth/HuggingFace, pass `output_scores=True` to `model.generate()`; in self-hosted vLLM/SGLang/OpenAI-compatible servers, pass `logprobs=True`. If a hosted API hides `logprobs`, `score_counterfactual_probe()` falls back cleanly to the answer-changed vs. answer-unchanged check alone.

### 8.2 Exact Flagging Rules and Confidence Formula

Let $\Delta p = p_{\text{orig}} - p_{\text{mask}}$ (`prob_drop`), with minimum drop threshold `min_prob_drop = 0.12`:

- **Rule 1 — No boxes cited (or empty answer):** Flag `UNGROUNDED_GUESS` → **`DEFER_TO_ANALYST`**, `calibrated_confidence = 0.10`.
- **Rule 2 — Answer stayed identical (within `1%`) AND $\Delta p < 0.12$:** Erasing the cited pixels did not shake the prediction. Flag `UNGROUNDED_GUESS` → **`DEFER_TO_ANALYST`**, capped low at:
  $$\text{conf} = \text{clip}\big(0.30 \cdot p_{\text{orig}} + \max(0, \Delta p),\; 0.05,\; 0.35\big)$$
- **Rule 3 — Answer changed (or $\Delta p \ge 0.12$):** Erasing the cited pixels broke the prediction, confirming visual reliance. Mark `PIXEL_GROUNDED` → **`AUTO_ACCEPT`**, with continuous confidence:
  $$\text{conf} = \text{clip}\big(0.85 \cdot p_{\text{orig}} + 0.15 \cdot \max(0, \Delta p),\; 0.45,\; 0.99\big)$$

#### Sample Probe Outputs

```json
// Example A: Grounded dual-axis calculation (bar + margin dot erased -> answer shifts 50.03 -> 51.05)
{
  "orig_answer": "50.03",
  "masked_answer": "51.05",
  "status": "PIXEL_GROUNDED",
  "action": "AUTO_ACCEPT",
  "answer_unchanged": false,
  "prob_drop": 0.33,
  "calibrated_confidence": 0.85
}
```

```json
// Example B: Ungrounded shortcut guess (bar + label erased -> answer stays 42 with high probability)
{
  "orig_answer": "42",
  "masked_answer": "42",
  "status": "UNGROUNDED_GUESS",
  "action": "DEFER_TO_ANALYST",
  "answer_unchanged": true,
  "prob_drop": 0.01,
  "calibrated_confidence": 0.29
}
```

### 8.3 Why Auto-Accepted Accuracy Increases

The mask check never edits the model's answer—it **filters** suspicious answers into a human-review queue. As long as the flagged subset contains a higher error rate than the unflagged subset, accuracy on the remaining auto-accepted answers rises (trading some automation coverage for fewer silent mistakes).

### 8.4 Evolution to CPU Ink-Cluster Masking (No OCR Needed)

Masking only the tight predicted bar box leaves printed numbers sitting `10`–`15 px` above vertical bars (e.g., `336.0`, `-19.4`) or to the right of horizontal bars (`0.48%`) completely readable. Simple aspect-ratio dilation (`width > 1.35 * height`) still failed on short floating waterfall bars like `-19.4`, which are wider than they are tall yet put their label **above** the bar.

We benchmarked two label-aware upgrades locally on CPU across waterfall, horizontal-bar, and dual-axis charts:

| Masking Method | CPU Latency per Chart | Waterfall (`-19.4`, `336.0`) | Horizontal (`0.48%`, `0.38%`, `0.21%`) | Dual-Axis (`204.2`) | Extra Dependencies |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Tight bar-only | `2–6 ms` | Missed both | Missed all 3 | Missed | None |
| **Ink-Cluster (default in `evals/pixel_mask_probe.py`)** | **`6–13 ms`** | **Masked both** | **Masked all 3** | **Masked `204.2`** | **None (`NumPy` + `SciPy`)** |
| OCR-aware (`RapidOCR` ONNX) | `460–540 ms` | Masked both | Masked all 3 | Masked `204.2` + `28.0%` | `rapidocr-onnxruntime`, `opencv` |

**Ink-Cluster masking** (`find_ink_cluster_label_boxes`) inspects a small halo around each predicted box (excluding the bar interior), thresholds dark-ink pixels relative to the 92nd-percentile canvas brightness, fuses neighboring characters horizontally into word/number blobs via `scipy.ndimage`, filters out noise and giant neighbor bars, and masks every compact text cluster adjacent to the bar top or bar end—in `~6–13 ms` on CPU with zero extra ML models.

---

## 9. Complete Benchmark Results and Split-Level Analysis (`N = 1,200`)

![Compact benchmark comparison across all models and ablations](docs/assets/benchmark_table.svg)

### 9.1 Key Experimental Findings

1. **Zero-shot models rarely localize chart elements:** Even `Qwen4-35B-A3B` reaches only `28.75%` Verified Reading (`G+A+`, `0.359` IoU). `Qwen3.5-9B` (`1.25%`) and `Gemma-4-26B` (`0.25%`) score near zero at `IoU >= 0.5` despite high raw answer accuracy—meaning `85%`–`89%` of their correct answers are ungrounded (`G-A+`).
2. **Answer-only RL visibly causes shortcut hacking:** Over `150` matched steps starting from the exact same Stage-1 SFT checkpoint (`39.25%` `G+A+`, `0.382` IoU), setting `w_spatial = 0` (**Answer-Only Control**) drops `G+A+` to `33.50%` (`-5.75` pts), drops `Mean IoU` to `0.368`, and inflates lucky guesses (`G-A+`) from `52.25%` to `58.50%` (`+6.25` pts). Adding `0.40 * R_spatial` reverses all three (`41.00%`–`41.25%` `G+A+`, `0.393`–`0.396` IoU, `50.75%` `G-A+`).
3. **A 4B model beats 9B–35B models on verifiable grounding without table forgetting:** Our fine-tuned `Qwen3.5-4B` beats `Qwen4-35B-A3B` by `+12.5` points on `G+A+` (`41.25%` vs. `28.75%`), preserves `89.0%`–`89.5%` on Table Reading (`+4.5` to `+5.0` pts above stock `84.5%`), and outperforms both `Qwen3.5-9B` (`70.83%`) and `Gemma-4-26B` (`73.58%`) on overall `N = 1,200` accuracy (`74.00%`).

### 9.2 Split-Level Selective Deferral & Risk-Coverage Curves (`v3_row6`)

Counterfactual pixel masking behaves very differently on **open-ended numeric questions** versus **multiple-choice / True-False questions**:

| Eval Split (`v3_row6`) | Selective AUROC | Acc @ `0%` Deferred | Acc @ `15%` Deferred | Acc @ `30%` Deferred | Acc @ `50%` Deferred | ConfErr ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Verified Reading (`500` open-ended charts)** | **`0.646`** | `78.4%` | `80.9%` | `81.7%` | **`87.6%`** (`+9.2` pts) | `50.9%` |
| **Table Reading (`200` visual tables)** | **`0.638`** | `89.0%` | `90.6%` | `88.6%` | **`98.0%`** (`+9.0` pts) | `68.2%` |
| **Financial Charts (`500` `FinChart-Bench`)** | `0.460` | `63.6%` | `63.5%` | `64.0%` | `60.0%` | `40.1%` |
| **Overall (`1,200` tests)** | `0.581` | `74.0%` | `76.5%` | `75.0%` | `78.3%` | **`45.8%`** |

**Why `FinChart-Bench` AUROC is lower (`0.460`) than open-ended charts (`0.646`) and tables (`0.638`):**  
On an open-ended numeric chart, erasing a bar forces the model to guess a different number (`50.03 → 51.05`). On `FinChart-Bench`, many items are 4-option multiple choice (`A/B/C/D`) or `True/False`: even with the target bar erased, the model still has a `25%`–`50%` chance of outputting the same option letter, causing the probe to defer `61.0%` of `FinChart-Bench` items. This makes counterfactual pixel masking best suited for **open-ended numeric extraction and table QA**.

---

## 10. Engineering Post-Mortem: Four Bugs Caught and Fixed

Four concrete bugs surfaced during development and independent code/results review—none of which would have been caught by standard loss curves alone:

1. **Qwen3.5 Jinja chat template silently deleted `<grounding>` during SFT (`v1`):** Qwen3.5's default chat template splits assistant messages on `<think>...</think>` and drops any text preceding `<think>`. Our first SFT checkpoint trained on zero `<grounding>` tokens (`Mean IoU = 0.00`). Overriding `tokenizer.chat_template` in `train/stage1_sft.py` with a non-stripping template immediately fixed grounding.
2. **Placeholder `<think>` traces broke multi-step math (`v1`):** In `v1`, `220` `RefChartQA` SFT rows used a short template (`"Grounded N elements and read the value X"`), which overwrote `Qwen3.5-4B`'s arithmetic ability (`FinChart-Bench = 42.4%`, `Table Reading = 69.0%`). Distilling verified step-by-step calculations for `189/220` rows and balancing `30` DocVQA + `30` synthetic tables jumped `FinChart-Bench` by `+19.6` pts (`62.0%` SFT / `63.6%` RL) and `Table Reading` by `+20.5` pts (`89.5%`).
3. **Tight bar masks left printed data labels readable (`v1` → `v3`):** Erasing only the bar rectangle left bar-top and bar-end values (`-19.4`, `336.0`, `0.48%`) intact, inverting `v1` Selective AUROC to `0.413`. Label-aware masking (now upgraded to CPU Ink-Cluster detection) + `<answer>`-token-only logprobs fixed the inversion (`0.646` AUROC on open-ended charts, `0.638` on tables).
4. **Prompt mismatch in `v2` Row 6:** Omitting `--verbal-confidence-prompt` in `v2` Row 6 shifted the system prompt relative to Row 5, dropping raw `FinChart-Bench` accuracy from `63.4%` to `56.4%`. Matching the prompt in `v3` restored `63.6%` (`0` regression vs. Row 5).

---

## 11. Qualitative Examples (Wins and Honest Failure Modes)

Held-out comparisons (red = ground truth, amber = stock `Qwen3.5-4B`, green = trained `Qwen3.5-4B`):

### 11.1 Waterfall Bridge (`G-A-` → `G+A+`)

Question: *"In the waterfall bridge, the magnitude of 'FX Impact' represents what percentage of the 'Ending Total'?"* (Gold: **`5.77`**)

Stock `Qwen3.5-4B` drew three misaligned boxes (`IoU = 0.00`), computed `100 - (19.4 / 336.0) * 100 = 94.22%`, and reported `0.95` verbal confidence. Our fine-tuned model boxed both exact bars (`IoU = 0.54`) and computed `(19.4 / 336.0) * 100 = 5.77%`.

![Waterfall bridge grounding and arithmetic comparison](docs/assets/example_waterfall_win.webp)

### 11.2 Dual-Axis Arithmetic Verified by Pixel Masking

Question: *"Using both axes, what is the implied Operating value (\$M) in Q3'21 (Revenue multiplied by Operating Margin)?"* (Gold: **`50.03`**)

Stock `Qwen3.5-4B` drifted on arithmetic (`49.93`), boxed the wrong region (`IoU = 0.04`), and reported `0.99` confidence. Our model computed **`50.03`**, improved box overlap `7.6×`, and shifted to `51.05` once the cited bar and line marker were erased (`AUTO_ACCEPT`).

![Dual-axis chart grounding and counterfactual pixel-mask check](docs/assets/example_dual_axis_mask.webp)

### 11.3 Honest Failure Mode (`G+A-`: Right Bars, Wrong Arithmetic)

On a held-out `RefChartQA` comparison (*"What is the difference in value between Lamb and Corn?"*, Gold: `0.57`), our model improved box alignment nearly `9×` (`IoU 0.08 → 0.69`) and boxed the exact two bars, yet misread the subtraction (`0.17` vs. `0.57`). Separating evaluation into four quadrants makes it immediately visible whether a failure is a **localization error** (`G-A-`) or a **calculation slip** (`G+A-`).

---

## 12. Compute, Cost, Latency, and Reproducibility

### 12.1 Hardware & Cost Breakdown

| Stage | Hardware | Duration | Cost |
| :--- | :--- | :---: | :---: |
| Data pipeline, twin rendering, pHash audit, unit tests | Local CPU (`CUDA_VISIBLE_DEVICES=""`) | ~35 min | `$0.00` |
| Pre-Training Architecture Gate (`Molmo3-4B` vs `Qwen3.5-4B`) | RunPod `RTX 4090` / `A40` | ~25 min | `~$0.35` |
| `v1` debugging + `v2` L40S SFT + Answer-Only GRPO + Full GRPO + `N=1,200` evals | RunPod `L40S 48 GB` | ~4.5 hrs | `~$4.53` |
| `v3` Row 6 full `N = 1,200` pixel-mask + `<answer>` logprob eval | RunPod `NVIDIA A40 48 GB` | 54 min | `$0.59` |
| **Total Cloud GPU Cost** | — | — | **`$5.47`** |

### 12.2 Inference Latency

- **Single-pass inference (no mask check):** ~`0.9`–`1.4 s` per chart on an A40/L40S (`batch_size = 8`–`12`).
- **With counterfactual pixel-mask check:** ~`2×` latency (`~2.0`–`3.4 s` per chart including `6`–`13 ms` CPU ink-cluster masking and the second forward pass).

### 12.3 Reproducing Every Result

```bash
# 1. Local CPU setup, tests (11/11), and zero-leakage Parquet bundle
export CUDA_VISIBLE_DEVICES=""
uv sync
uv run pytest
uv run python -m data_pipeline.export_bundle --build-all

# 2. Cloud GPU training (48 GB L40S / A40 / A6000)
bash scripts/runpod_bootstrap.sh
python3 train/stage1_sft.py --bundle-dir data/bundle --output-dir checkpoints/v2_stage1_sft
python3 train/stage2_perceptual_grpo.py \
  --bundle-dir data/bundle \
  --sft-adapter checkpoints/v2_stage1_sft \
  --ablation full-twsg \
  --gpu-profile 48gb \
  --max-steps 150 \
  --output-dir checkpoints/v2_stage2_twsg_grpo

# 3. Full N=1,200 evaluation with counterfactual pixel-mask verification
python3 evals/run_eval.py \
  --row-id v3_row6_qwen35_twsg_grpo_label_aware_mask \
  --model-path checkpoints/v2_stage2_twsg_grpo \
  --output-json results/v3_row6_qwen35_twsg_grpo_label_aware_mask.json \
  --verbal-confidence-prompt \
  --enable-pixel-mask-probe \
  --batch-size 8
```

### 12.4 Limitations

- **Dense multi-panel charts at 4B size:** On complex real-world financial slides, a small 4B model (`63.6%`) still trails a 35B model (`78.8%`). It works best as an analyst assistant that highlights the exact bars it read and flags uncertain answers for review, rather than running unattended.
- **Multiple-choice and True/False questions:** Erasing the cited bars reliably catches guesses on open-ended numeric charts (lifting accuracy from `78.4%` to `87.6%` when deferring the bottom half) and visual tables (`89.0%` to `98.0%`). On `A/B/C/D` or `True/False` questions, erasing the bar is less reliable because the model can still pick the same option by chance.
- **Extra latency when verifying:** Running the pixel-mask check requires a second pass over the masked image, roughly doubling response time (`~2.0`–`3.4 s` per chart vs. `~1.0`–`1.4 s` without verification).
- **Occasional math slips:** Even when the model boxes the exact right bars, it can still make a small subtraction or percentage mistake.
- **Single-image input per query:** Training examples and `<grounding>` boxes (`[x0, y0, x1, y1]`) assume one chart or table image per prompt (no `image_id` index), and `evals/pixel_mask_probe.py` masks one image at a time. Cross-chart comparisons require querying each chart separately or combining them onto one canvas.

---

## 13. Citation

```bibtex
@misc{chartgroundingrl2026,
  title  = {Chart Grounding RL: Verifiable Financial Chart Reading with Reinforcement Learning and Pixel-Mask Verification},
  author = {Chart Grounding RL Contributors},
  year   = {2026},
  url    = {https://github.com/scholarstree/chart-grounding-rl}
}
```
