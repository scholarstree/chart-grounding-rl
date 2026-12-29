---
title: Chart Grounding RL
emoji: 📊
colorFrom: red
colorTo: yellow
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
short_description: Verifiable chart reading & pixel-mask verification
startup_duration_timeout: 30m
license: apache-2.0
models:
  - mundasuto/qwen3.5-4b-chart-grounding-rl
  - unsloth/Qwen3.5-4B
---

# Chart Grounding RL — Live Demo

Interactive demo for **[`mundasuto/qwen3.5-4b-chart-grounding-rl`](https://huggingface.co/mundasuto/qwen3.5-4b-chart-grounding-rl)** ([GitHub repository](https://github.com/scholarstree/chart-grounding-rl) · [Technical Report](https://github.com/scholarstree/chart-grounding-rl/blob/main/TECHNICAL_REPORT.md)).

1. **Pass 1 (Grounded Reading):** Predicts `[x0, y0, x1, y1]` bounding boxes around the exact bars, points, or table cells it reads, shows step-by-step arithmetic, and gives the final answer.
2. **Inference-Time Pixel-Mask Check:** Erases those cited bars plus adjacent printed numbers on CPU (ink-cluster connected-component mask, no OCR model) and asks the question a second time—marking answers **`Auto-Accept`** when erasing the pixels breaks the prediction, or **`Ask Human`** when the answer stays unchanged.
