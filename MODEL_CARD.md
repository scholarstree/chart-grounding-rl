---
license: apache-2.0
base_model: unsloth/Qwen3.5-4B
library_name: peft
pipeline_tag: image-text-to-text
tags:
  - vision-language
  - chart-qa
  - visual-grounding
  - reinforcement-learning
  - lora
  - finance
---

# Qwen3.5-4B — Chart Grounding RL

**4B vision-language adapter trained to box the exact chart bars or table cells it reads before calculating an answer.**

[![Live Space](https://img.shields.io/badge/%F0%9F%9A%80%20Live%20Demo-HF%20ZeroGPU%20Space-FF4B4B?style=flat-square)](https://huggingface.co/spaces/mundasuto/chart-grounding-rl)
[![GitHub Repo](https://img.shields.io/badge/%F0%9F%92%BB%20GitHub-scholarstree%2Fchart--grounding--rl-0F172A?style=flat-square)](https://github.com/scholarstree/chart-grounding-rl)
[![Technical Report](https://img.shields.io/badge/%F0%9F%93%84%20Technical%20Report-Read%20on%20GitHub-4F46E5?style=flat-square)](https://github.com/scholarstree/chart-grounding-rl/blob/main/TECHNICAL_REPORT.md)
[![Base Model](https://img.shields.io/badge/Base%20Model-unsloth%2FQwen3.5--4B-059669?style=flat-square)](https://huggingface.co/unsloth/Qwen3.5-4B)
[![License](https://img.shields.io/badge/License-Apache--2.0-10B981?style=flat-square)](https://github.com/scholarstree/chart-grounding-rl/blob/main/LICENSE)

Stock vision models frequently guess chart numbers without looking at the right bar—and still claim `>80%` confidence on most wrong answers.

This `bf16` LoRA adapter (`148 MB`, `0.85%` trainable weights on `unsloth/Qwen3.5-4B`) trains the model to output **`[x0, y0, x1, y1]` bounding boxes** (`0–1000` scale) around the chart elements it reads, followed by a concise calculation and final answer. Paired with our CPU pixel-mask check in [`chart-grounding-rl`](https://github.com/scholarstree/chart-grounding-rl), it verifies at inference time whether the answer actually depended on those cited pixels.

![Training and inference verification pipeline](assets/twsg_grpo_pipeline.svg)

---

## 📊 Benchmark Results (`1,200` Held-Out Charts & Tables)

Evaluated on `500` real financial charts (`FinChart-Bench`), `500` boxed multi-axis/bar/waterfall charts (including `100` edited-value twin pairs), and `200` visual tables (`0` image overlap with training):

![Benchmark comparison across open-weight models and 4B training stages](assets/benchmark_table.svg)

- ✅ **Verified reading (`0.75%` → `41.25%`):** Lifts right-box + right-answer accuracy `55×` over stock `Qwen3.5-4B`, outperforming `Qwen4-35B` (`28.75%`), `Qwen3.5-9B` (`1.25%`), and `Gemma-4-26B` (`0.25%`).
- 📑 **Table reading preserved (`89.0%`):** Mixing `15%` visual tables during training prevents table forgetting (`+4.5` points over stock `Qwen3.5-4B`).
- 🛡️ **Confident errors cut from `80.2%` to `45.8%`:** With the inference-time pixel-mask wrapper, auto-accepted accuracy rises to **`76.3%`** overall (and **`87.6%`** on open-ended charts / **`98.0%`** on tables at `50%` human deferral).

---

## 🔍 Sample Output

![Dual-axis chart grounding and pixel-mask verification](assets/example_dual_axis_mask.webp)

**Question:** *"Using both axes, what is the implied Operating value (\$M) in Q3'21 (computed as Revenue multiplied by Operating Margin)? Round to 2 decimal places."*

```xml
<grounding>[{"label": "Q3'21 Revenue bar", "box": [388, 268, 452, 830]}, {"label": "Q3'21 Operating Margin marker", "box": [412, 341, 428, 377]}]</grounding>
<think>In Q3'21, Revenue is 204.2 $M (left axis) and Operating Margin is 24.5% (right axis). 204.2 * (24.5 / 100) = 50.03.</think>
<answer>50.03</answer>
```

---

## 🚀 Quickstart (Python Inference)

> **Important loading note:** Because `Qwen3.5-4B` uses hybrid Gated DeltaNet attention layers, load in **`bf16`** (`load_in_4bit=False`, `load_in_16bit=True`, `fast_inference=False`).

```python
from PIL import Image
from unsloth import FastVisionModel

SYSTEM_PROMPT = (
    "You are a precise visual chart and financial table analyst. "
    "Inspect the image carefully and respond in a single pass using exact XML tags:\n"
    '1. <grounding>[{"label": "element description", "box": [x0, y0, x1, y1]}]</grounding> '
    "containing integer bounding boxes normalized to [0, 1000] (top-left origin) for every "
    "bar, marker, axis label, footnote, or table cell required to answer the question.\n"
    "2. <think>Concise step-by-step reading of the grounded values and arithmetic (under 100 words).</think>\n"
    "3. <answer>Final concise answer only (numeric value without extra prose, option letter, or True/False).</answer>"
)

model, tokenizer = FastVisionModel.from_pretrained(
    model_name="mundasuto/qwen3.5-4b-chart-grounding-rl",
    load_in_4bit=False,
    load_in_16bit=True,
    fast_inference=False,
)
FastVisionModel.for_inference(model)

image = Image.open("chart.png").convert("RGB")
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": f"{SYSTEM_PROMPT}\n\nQuestion: What is Q3'21 Revenue multiplied by Operating Margin?"},
        ],
    }
]

inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
).to("cuda")

outputs = model.generate(**inputs, max_new_tokens=320, do_sample=False)
print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

For the CPU pixel-mask verification wrapper (`evals/pixel_mask_probe.py`), evaluation runner, and training scripts, clone [`scholarstree/chart-grounding-rl`](https://github.com/scholarstree/chart-grounding-rl).

---

## ⚙️ Training Summary

- **Base model:** `unsloth/Qwen3.5-4B` (Apache-2.0)
- **Adapter:** `bf16` LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.0` across vision + language attention and MLP modules; `38.76M` trainable parameters / `0.85%`)
- **Stage 1 — Supervised warm-up (`400` examples, `3` passes):** `220` boxed real charts with verified step-by-step calculations, `120` Matplotlib dual-axis/waterfall/footnote twin charts, and `60` visual tables (`30` DocVQA + `30` synthetic financial tables).
- **Stage 2 — Reinforcement learning (`2,000` examples, `150` steps, `4` tries per chart):** Scored on CPU (`<1 ms`) combining box overlap (`0.40` weight), numeric/exact answer accuracy (`1.00` weight), and valid XML format + brevity (`0.25` weight), with `15%` visual-table replay.
- **Zero-leakage check:** `0` SHA-256 or 256-bit perceptual hash collisions between all `2,400` training images and `1,200` held-out test images (`min_hamming_distance = 18`).

---

## ⚠️ Limitations

- **Dense multi-panel charts at 4B size:** On complex real-world financial slides, a 4B model (`63.6%`) trails a 35B model (`78.8%`). Best used as an analyst assistant with visible evidence boxes rather than unattended execution.
- **Multiple-choice and True/False masking:** Pixel-mask verification works well on open-ended numeric charts (`78.4%` → `87.6%` at `50%` deferral) and tables (`89.0%` → `98.0%`), but is less reliable on `A/B/C/D` or `True/False` questions where the same option can be picked by chance after masking.
- **Extra latency when verifying:** Running the optional pixel-mask check requires a second pass over the masked image (`~2×` inference time).
- **Occasional math slips:** Even when the model boxes the right bars, it can occasionally make a subtraction or percentage error.
- **Single-image input per query:** `<grounding>` boxes (`[x0, y0, x1, y1]`) have no `image_id` index and were trained on one image per prompt; compare multiple charts by querying each image separately or stitching them onto one canvas.

---

## 📝 Citation

```bibtex
@misc{chartgroundingrl2026,
  title  = {Chart Grounding RL: Verifiable Financial Chart Reading with Reinforcement Learning and Pixel-Mask Verification},
  author = {Chart Grounding RL Contributors},
  year   = {2026},
  url    = {https://github.com/scholarstree/chart-grounding-rl}
}
```
