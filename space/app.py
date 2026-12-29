"""ZeroGPU Gradio Space for Chart Grounding RL (Qwen3.5-4B + CPU Ink-Cluster Pixel-Mask Check)."""

from __future__ import annotations

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

# IMPORTANT: Import `spaces` before `torch` or `transformers` so ZeroGPU installs its CUDA hooks.
try:
    import spaces
except ImportError:  # Local CPU syntax/UI smoke check fallback
    class _DummySpaces:
        @staticmethod
        def GPU(*_args, **_kwargs):
            def _wrap(fn):
                return fn
            return _wrap

    spaces = _DummySpaces()  # type: ignore[assignment]

import json
import math
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import torch
from peft import PeftModel
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

BASE_MODEL_ID = "unsloth/Qwen3.5-4B"
ADAPTER_ID = "mundasuto/qwen3.5-4b-chart-grounding-rl"
MAX_IMAGE_SIDE_PX = 768

SYSTEM_PROMPT = (
    "You are a precise visual chart and financial table analyst. "
    "Inspect the image carefully and respond in a single pass using exact XML tags:\n"
    '1. <grounding>[{"label": "element description", "box": [x0, y0, x1, y1]}]</grounding> '
    "containing integer bounding boxes normalized to [0, 1000] (top-left origin) for every "
    "bar, marker, axis label, footnote, or table cell required to answer the question.\n"
    "2. <think>Concise step-by-step reading of the grounded values and arithmetic (under 100 words).</think>\n"
    "3. <answer>Final concise answer only (numeric value without extra prose, option letter, or True/False).</answer>\n"
    "After </answer>, also output <confidence>p</confidence> where p is a decimal in [0.00, 1.00] "
    "estimating the probability that your answer is exact."
)

_GROUNDING_RE = re.compile(r"<grounding>\s*(.*?)\s*</grounding>", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
_NUM_RE = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?")

processor: Any = None
model: Any = None

if os.environ.get("CHART_RL_SKIP_MODEL_LOAD") != "1":
    processor = AutoProcessor.from_pretrained(BASE_MODEL_ID)
    _base = Qwen3_5ForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=True,
    )
    model = (
        PeftModel.from_pretrained(_base, ADAPTER_ID, torch_device="cpu")
        .merge_and_unload()
        .to("cuda")
        .eval()
    )


@dataclass(frozen=True)
class Box1000:
    x0: int
    y0: int
    x1: int
    y1: int
    label: str = ""

    def to_pixels(self, w: int, h: int) -> tuple[int, int, int, int]:
        px0 = max(0, min(w - 1, round((self.x0 / 1000.0) * w)))
        py0 = max(0, min(h - 1, round((self.y0 / 1000.0) * h)))
        px1 = max(px0 + 1, min(w, round((self.x1 / 1000.0) * w)))
        py1 = max(py0 + 1, min(h, round((self.y1 / 1000.0) * h)))
        return px0, py0, px1, py1


def parse_response(text: str) -> tuple[list[Box1000], str, str]:
    boxes: list[Box1000] = []
    gm = _GROUNDING_RE.search(text)
    if gm:
        try:
            items = json.loads(gm.group(1).strip())
            if isinstance(items, dict):
                items = [items]
            if isinstance(items, list):
                for item in items:
                    coords = item.get("box") or item.get("bbox_2d") or item.get("bbox") if isinstance(item, dict) else item
                    lbl = str(item.get("label", "")) if isinstance(item, dict) else ""
                    if isinstance(coords, list) and len(coords) == 4:
                        x0, y0, x1, y1 = [round(float(v)) for v in coords]
                        if 0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000:
                            boxes.append(Box1000(x0, y0, x1, y1, lbl))
        except (json.JSONDecodeError, TypeError, ValueError):
            boxes = []
    think = _THINK_RE.search(text).group(1).strip() if _THINK_RE.search(text) else ""
    answer = _ANSWER_RE.search(text).group(1).strip() if _ANSWER_RE.search(text) else text.strip()
    return boxes, think, answer


def resize_max_side(img: Image.Image, max_side: int = MAX_IMAGE_SIDE_PX) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    scale = max_side / float(max(w, h))
    return img.resize(
        (max(1, round(w * scale)), max(1, round(h * scale))),
        Image.Resampling.LANCZOS,
    )


def draw_grounding_overlay(img: Image.Image, boxes: list[Box1000]) -> Image.Image:
    out = img.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    font = ImageFont.load_default()
    palette = [(5, 150, 105), (16, 185, 129), (13, 148, 136), (37, 99, 235)]
    for idx, b in enumerate(boxes, start=1):
        color = palette[(idx - 1) % len(palette)]
        px0, py0, px1, py1 = b.to_pixels(w, h)
        draw.rectangle([px0, py0, px1, py1], outline=color, width=3)
        tag = f"#{idx} {b.label[:24]}".strip()
        ty = max(2, py0 - 16)
        tw = min(w - px0 - 2, max(36, len(tag) * 6 + 10))
        draw.rectangle([px0, ty, px0 + tw, ty + 15], fill=color)
        draw.text((px0 + 4, ty + 2), tag, fill=(255, 255, 255), font=font)
    return out


def find_ink_cluster_label_boxes(
    arr: np.ndarray,
    px_boxes: list[tuple[int, int, int, int]],
    bg_luma: float,
) -> list[tuple[int, int, int, int]]:
    """Discover adjacent printed numeric labels via dark-ink connected components (~6-13 ms CPU)."""
    h, w = arr.shape[:2]
    ink_thresh = bg_luma - 38.0
    gray = (
        0.299 * arr[..., 0].astype(np.float32)
        + 0.587 * arr[..., 1].astype(np.float32)
        + 0.114 * arr[..., 2].astype(np.float32)
    )
    bar_mask = np.zeros((h, w), dtype=bool)
    for x0, y0, x1, y1 in px_boxes:
        bar_mask[max(0, y0 - 2) : min(h, y1 + 2), max(0, x0 - 2) : min(w, x1 + 2)] = True

    structure = np.ones((3, 9), dtype=bool)
    extra: list[tuple[int, int, int, int]] = []
    for x0, y0, x1, y1 in px_boxes:
        rx0 = max(0, x0 - 16)
        ry0 = max(0, y0 - max(34, int(0.08 * h)))
        rx1 = min(w, x1 + max(56, int(0.11 * w)))
        ry1 = min(h, y1 + 12)
        if rx1 <= rx0 or ry1 <= ry0:
            continue

        roi_ink = (gray[ry0:ry1, rx0:rx1] < ink_thresh) & (~bar_mask[ry0:ry1, rx0:rx1])
        if not roi_ink.any():
            continue

        fused = ndimage.binary_dilation(roi_ink, structure=structure)
        labeled, num = ndimage.label(fused)
        if num == 0:
            continue

        for idx, slc in enumerate(ndimage.find_objects(labeled), start=1):
            if slc is None:
                continue
            ys, xs = slc
            cy0, cy1 = ry0 + ys.start, ry0 + ys.stop
            cx0, cx1 = rx0 + xs.start, rx0 + xs.stop
            cw, ch = cx1 - cx0, cy1 - cy0
            ink_px = int(np.sum(roi_ink[ys, xs] & (labeled[ys, xs] == idx)))
            fill_ratio = ink_px / float(max(1, cw * ch))
            if ink_px < 10 or ch > 34 or cw > 110:
                continue
            if fill_ratio > 0.72 and ch > 14:
                continue

            cx_mid, cy_mid = 0.5 * (cx0 + cx1), 0.5 * (cy0 + cy1)
            above_match = (x0 - 18 <= cx_mid <= x1 + 18) and (
                y0 - max(32, int(0.075 * h)) <= cy1 <= y0 + 8
            )
            right_match = (
                (y0 - 4 <= cy_mid <= y1 + 4)
                and (x1 - 6 <= cx0 <= x1 + max(48, int(0.095 * w)))
                and ((x1 - x0) / float(w) >= 0.18)
            )
            if above_match or right_match:
                extra.append((max(0, cx0 - 4), max(0, cy0 - 4), min(w, cx1 + 4), min(h, cy1 + 4)))
    return extra


def apply_ink_cluster_mask(img: Image.Image, boxes: list[Box1000]) -> tuple[Image.Image, int, float]:
    t0 = time.perf_counter()
    rgb = img.convert("RGB")
    if not boxes:
        return rgb.copy(), 0, 0.0
    arr = np.asarray(rgb, dtype=np.uint8).copy()
    h, w = arr.shape[:2]
    bg_fill = np.percentile(arr.reshape(-1, 3), 92, axis=0).reshape(1, 1, 3).astype(np.float32)
    bg_luma = float(0.299 * bg_fill[0, 0, 0] + 0.587 * bg_fill[0, 0, 1] + 0.114 * bg_fill[0, 0, 2])
    blurred_arr = np.asarray(rgb.filter(ImageFilter.GaussianBlur(radius=14.0)), dtype=np.float32)

    raw_px = [b.to_pixels(w, h) for b in boxes]
    extra_labels = find_ink_cluster_label_boxes(arr, raw_px, bg_luma=bg_luma)
    side_px = max(2, round(0.008 * w))
    padded_primary = [
        (max(0, x0 - side_px), max(0, y0 - 2), min(w, x1 + side_px), min(h, y1 + 2))
        for x0, y0, x1, y1 in raw_px
    ]
    for px0, py0, px1, py1 in padded_primary + extra_labels:
        patch = 0.90 * bg_fill + 0.10 * blurred_arr[py0:py1, px0:px1]
        arr[py0:py1, px0:px1] = np.clip(np.round(patch), 0, 255).astype(np.uint8)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return Image.fromarray(arr, mode="RGB"), len(extra_labels), elapsed_ms


def answers_equivalent(ans_a: str, ans_b: str) -> bool:
    a, b = ans_a.strip().rstrip("%$"), ans_b.strip().rstrip("%$")
    if not a or not b:
        return False
    if a.lower() == b.lower():
        return True
    ma, mb = _NUM_RE.search(a), _NUM_RE.search(b)
    if ma and mb:
        try:
            va = float(ma.group(0).replace(",", ""))
            vb = float(mb.group(0).replace(",", ""))
            denom = max(abs(va), 1e-6)
            return abs(va - vb) / denom <= 0.01
        except ValueError:
            return False
    return False


def _extract_answer_logprob(gen_ids: torch.Tensor, scores: tuple[torch.Tensor, ...]) -> float | None:
    if not scores:
        return None
    tok = processor.tokenizer
    pad_id = tok.pad_token_id
    eos_id = tok.eos_token_id

    tok_ids: list[int] = []
    tok_lps: list[float] = []
    for step_idx, logits in enumerate(scores):
        if step_idx >= len(gen_ids):
            break
        tid = int(gen_ids[step_idx].item())
        if pad_id is not None and tid == pad_id:
            break
        log_p = torch.log_softmax(logits[0].float(), dim=-1)
        tok_ids.append(tid)
        tok_lps.append(float(log_p[tid].item()))
        if eos_id is not None and tid == eos_id:
            break

    if not tok_lps:
        return None

    ans_lps: list[float] = []
    running = ""
    in_ans = False
    for tid, lp in zip(tok_ids, tok_lps):
        piece = tok.decode([tid], skip_special_tokens=True)
        running += piece
        if not in_ans:
            if "<answer>" in running:
                in_ans = True
                tag_end = running.find("<answer>") + len("<answer>")
                if len(running) > tag_end:
                    ans_lps.append(lp)
        else:
            if "</answer>" in running:
                break
            ans_lps.append(lp)

    selected = ans_lps if ans_lps else tok_lps
    return float(sum(selected) / len(selected))


def _single_forward(pil_img: Image.Image, question: str) -> tuple[str, float | None]:
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        pil_img.save(tmp.name, format="PNG")
        tmp_path = tmp.name

    try:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "path": tmp_path},
                    {"type": "text", "text": f"{SYSTEM_PROMPT}\n\nQuestion: {question}"},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to("cuda")
        for key in ("pixel_values", "pixel_values_videos"):
            if key in inputs:
                inputs[key] = inputs[key].to(dtype=model.dtype)

        prompt_len = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=320,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                use_cache=True,
            )
        gen_ids = out.sequences[0][prompt_len:]
        raw_text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
        mean_lp = _extract_answer_logprob(gen_ids, out.scores)
        return raw_text, mean_lp
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


@spaces.GPU(duration=90)
def analyze_chart(
    image: Image.Image | None,
    question: str,
    run_mask_check: bool = True,
) -> tuple[Image.Image | None, Image.Image | None, str, str]:
    if image is None:
        raise gr.Error("Upload or select a chart image first.")
    if not question or not question.strip():
        raise gr.Error("Enter a question about the chart.")

    resized = resize_max_side(image, MAX_IMAGE_SIDE_PX)
    t0 = time.perf_counter()
    orig_raw, orig_lp = _single_forward(resized, question.strip())
    pass1_sec = time.perf_counter() - t0

    boxes, think, answer = parse_response(orig_raw)
    grounded_img = draw_grounding_overlay(resized, boxes)
    p_orig = math.exp(max(-20.0, min(0.0, orig_lp))) if orig_lp is not None else None

    if not run_mask_check:
        summary_md = (
            f"### Answer: `{answer}`\n\n"
            f"- **Reasoning:** {think or '—'}\n"
            f"- **Boxes cited:** `{len(boxes)}` (`{pass1_sec:.2f}s`)\n"
            f"- **Pixel-mask check:** Skipped"
        )
        return grounded_img, None, summary_md, orig_raw

    masked_img, n_ink_labels, mask_ms = apply_ink_cluster_mask(resized, boxes)
    if not boxes or not answer:
        summary_md = (
            f"### Answer: `{answer or '—'}` · ⚠️ **Ask Human**\n\n"
            f"- **Why flagged:** Model cited zero valid `<grounding>` boxes (`confidence = 0.10`).\n"
            f"- **Reasoning:** {think or '—'}"
        )
        return grounded_img, masked_img, summary_md, orig_raw

    t1 = time.perf_counter()
    masked_raw, masked_lp = _single_forward(masked_img, question.strip())
    pass2_sec = time.perf_counter() - t1
    _, _, masked_answer = parse_response(masked_raw)

    p_mask = math.exp(max(-20.0, min(0.0, masked_lp))) if masked_lp is not None else None
    prob_drop = (p_orig - p_mask) if (p_orig is not None and p_mask is not None) else None
    unchanged = answers_equivalent(answer, masked_answer)

    if unchanged and (prob_drop is None or prob_drop < 0.12):
        verdict_badge = "⚠️ **Ask Human** (`DEFER_TO_ANALYST`)"
        conf = 0.20 if p_orig is None else max(0.05, min(0.35, 0.30 * p_orig + max(0.0, prob_drop or 0.0)))
        reason = (
            f"Erasing `{len(boxes)}` cited bar(s) + `{n_ink_labels}` nearby label(s) left the answer "
            f"unchanged (`{answer}` → `{masked_answer}`"
            + (f", prob drop `{prob_drop:+.2f}` < `0.12`" if prob_drop is not None else "")
            + ")."
        )
    else:
        verdict_badge = "✅ **Auto-Accept** (`PIXEL_GROUNDED`)"
        if unchanged:
            conf = min(0.95, 0.50 + 0.45 * (p_orig or 0.7) + 0.30 * (prob_drop or 0.0))
        else:
            conf = (
                max(0.45, min(0.99, 0.85 * p_orig + 0.15 * max(0.0, prob_drop or 0.0)))
                if p_orig is not None
                else 0.88
            )
        reason = (
            f"Erasing `{len(boxes)}` cited bar(s) + `{n_ink_labels}` nearby label(s) shifted the answer "
            f"from **`{answer}`** → **`{masked_answer}`**, confirming the prediction relied on those pixels."
        )

    prob_line = (
        f"`p_orig = {p_orig:.2f}` → `p_mask = {p_mask:.2f}` (`prob_drop = {prob_drop:+.2f}`)"
        if (p_orig is not None and p_mask is not None and prob_drop is not None)
        else "—"
    )
    summary_md = (
        f"### Answer: `{answer}` · {verdict_badge}\n\n"
        f"- **Calibrated confidence:** `{conf:.2f}` ({prob_line})\n"
        f"- **Verification detail:** {reason}\n"
        f"- **Step-by-step calculation:** {think or '—'}\n"
        f"- **Timing:** Pass 1 `{pass1_sec:.2f}s` · CPU ink-cluster mask `{mask_ms:.1f} ms` · Pass 2 `{pass2_sec:.2f}s`"
    )
    combined_raw = (
        f"=== PASS 1 (ORIGINAL CHART) ===\n{orig_raw}\n\n"
        f"=== PASS 2 (INK-CLUSTER MASKED CHART) ===\n{masked_raw}"
    )
    return grounded_img, masked_img, summary_md, combined_raw


EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"

with gr.Blocks(title="Chart Grounding RL") as demo:
    gr.Markdown(
        "# 📊 Chart Grounding RL — Verifiable Chart Reading\n"
        "Fine-tuned **[`Qwen3.5-4B` LoRA](https://huggingface.co/mundasuto/qwen3.5-4b-chart-grounding-rl)** "
        "([GitHub](https://github.com/scholarstree/chart-grounding-rl) · "
        "[Technical Report](https://github.com/scholarstree/chart-grounding-rl/blob/main/TECHNICAL_REPORT.md)) "
        "that boxes the exact bars or cells it reads before calculating an answer, then erases those pixels on CPU "
        "to verify the answer actually depended on them."
    )

    with gr.Row():
        with gr.Column(scale=5):
            in_img = gr.Image(type="pil", label="Chart or Visual Table (Single Image)")
            in_q = gr.Textbox(
                label="Question",
                placeholder="e.g., Using both axes, what is Q3'21 Revenue multiplied by Operating Margin?",
                lines=2,
            )
            in_mask = gr.Checkbox(
                value=True,
                label="Run inference-time pixel-mask check (erases cited bars + nearby numbers and re-asks)",
            )
            run_btn = gr.Button("Analyze & Verify Chart", variant="primary")

        with gr.Column(scale=7):
            out_summary = gr.Markdown(label="Verification Result")
            with gr.Row():
                out_grounded = gr.Image(type="pil", label="1. Predicted Grounding Boxes (Pass 1)")
                out_masked = gr.Image(type="pil", label="2. Ink-Cluster Masked Chart (Pass 2 Input)")
            with gr.Accordion("Raw XML Outputs (Pass 1 & Pass 2)", open=False):
                out_raw = gr.Code(language=None, label="Model Output")

    gr.Examples(
        label="One-Click Held-Out Examples",
        examples=[
            [
                str(EXAMPLES_DIR / "dual_axis.png"),
                "Using both axes, what is the implied Operating value ($M) in Q3'21 (computed as Revenue multiplied by Operating Margin)? Round to 2 decimal places.",
                True,
            ],
            [
                str(EXAMPLES_DIR / "waterfall.png"),
                "In the waterfall bridge, the magnitude of 'FX Impact' represents what percentage of the 'Ending Total'? Give the numeric percentage rounded to 2 decimal places.",
                True,
            ],
            [
                str(EXAMPLES_DIR / "horizontal_bars.png"),
                "How many bars are shown in the chart?",
                True,
            ],
        ],
        inputs=[in_img, in_q, in_mask],
    )

    run_btn.click(
        fn=analyze_chart,
        inputs=[in_img, in_q, in_mask],
        outputs=[out_grounded, out_masked, out_summary, out_raw],
    )

if __name__ == "__main__":
    demo.launch()
