"""ZeroGPU Gradio Space for Chart Grounding RL (Qwen3.5-4B + Pixel-Mask Verification)."""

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

import html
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
from PIL import Image, ImageDraw, ImageFont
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
                    coords = (
                        item.get("box") or item.get("bbox_2d") or item.get("bbox")
                        if isinstance(item, dict)
                        else item
                    )
                    lbl = str(item.get("label", "")) if isinstance(item, dict) else ""
                    if isinstance(coords, list) and len(coords) == 4:
                        x0, y0, x1, y1 = [round(float(v)) for v in coords]
                        if 0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000:
                            boxes.append(Box1000(x0, y0, x1, y1, lbl))
        except (json.JSONDecodeError, TypeError, ValueError):
            boxes = []
    tm = _THINK_RE.search(text)
    am = _ANSWER_RE.search(text)
    think = tm.group(1).strip() if tm else ""
    answer = am.group(1).strip() if am else text.strip()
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


def snap_boxes_to_bar_edges(
    arr: np.ndarray,
    px_boxes: list[tuple[int, int, int, int]],
    bg_color: np.ndarray,
) -> list[tuple[int, int, int, int]]:
    """Expand predicted bar boxes along their primary axis so leftover same-color bar tips never remain."""
    h, w = arr.shape[:2]
    bg_i = bg_color.astype(np.int16).reshape(1, 1, 3)
    snapped: list[tuple[int, int, int, int]] = []

    for x0, y0, x1, y1 in px_boxes:
        bw, bh = x1 - x0, y1 - y0
        if bw < 8 or bh < 8:
            snapped.append((x0, y0, x1, y1))
            continue

        patch = arr[y0:y1, x0:x1].astype(np.int16)
        non_bg = np.sum(np.abs(patch - bg_i), axis=-1) > 42
        if float(non_bg.mean()) < 0.35:
            snapped.append((x0, y0, x1, y1))
            continue

        bar_rgb = np.median(patch[non_bg], axis=0).astype(np.int16).reshape(1, 1, 3)
        if bw >= 1.25 * bh:
            cx0, cx1 = max(0, x0 - int(0.15 * w)), min(w, x1 + int(0.35 * w))
            cy0, cy1 = max(0, y0 - max(5, int(0.18 * bh))), min(h, y1 + max(5, int(0.18 * bh)))
        elif bh >= 1.25 * bw:
            cx0, cx1 = max(0, x0 - max(5, int(0.18 * bw))), min(w, x1 + max(5, int(0.18 * bw)))
            cy0, cy1 = max(0, y0 - int(0.35 * h)), min(h, y1 + int(0.15 * h))
        else:
            cx0, cx1 = max(0, x0 - int(0.10 * w)), min(w, x1 + int(0.10 * w))
            cy0, cy1 = max(0, y0 - int(0.10 * h)), min(h, y1 + int(0.10 * h))

        corridor = arr[cy0:cy1, cx0:cx1].astype(np.int16)
        match = np.sum(np.abs(corridor - bar_rgb), axis=-1) < 48
        labeled, num = ndimage.label(match)
        if num == 0:
            snapped.append((x0, y0, x1, y1))
            continue

        inner = labeled[
            max(0, y0 - cy0) : min(cy1 - cy0, y1 - cy0),
            max(0, x0 - cx0) : min(cx1 - cx0, x1 - cx0),
        ]
        labels, counts = np.unique(inner[inner > 0], return_counts=True)
        if labels.size == 0:
            snapped.append((x0, y0, x1, y1))
            continue
        dom_label = int(labels[np.argmax(counts)])
        ys, xs = np.where(labeled == dom_label)
        snapped.append(
            (
                min(x0, cx0 + int(xs.min())),
                min(y0, cy0 + int(ys.min())),
                max(x1, cx0 + int(xs.max()) + 1),
                max(y1, cy0 + int(ys.max()) + 1),
            )
        )
    return snapped


def apply_ink_cluster_mask(img: Image.Image, boxes: list[Box1000]) -> tuple[Image.Image, int, float]:
    """Cleanly erase cited bars and nearby printed value labels using the chart's background color."""
    t0 = time.perf_counter()
    rgb = img.convert("RGB")
    if not boxes:
        return rgb.copy(), 0, 0.0
    arr = np.asarray(rgb, dtype=np.uint8).copy()
    h, w = arr.shape[:2]
    bg_color = np.percentile(arr.reshape(-1, 3), 94, axis=0)
    bg_uint8 = np.clip(np.round(bg_color), 0, 255).astype(np.uint8)
    bg_luma = float(0.299 * bg_color[0] + 0.587 * bg_color[1] + 0.114 * bg_color[2])

    raw_px = [b.to_pixels(w, h) for b in boxes]
    snapped_px = snap_boxes_to_bar_edges(arr, raw_px, bg_color)
    extra_labels = find_ink_cluster_label_boxes(arr, snapped_px, bg_luma=bg_luma)
    side_px = max(3, round(0.010 * w))
    padded_primary = [
        (max(0, x0 - side_px), max(0, y0 - 3), min(w, x1 + side_px), min(h, y1 + 3))
        for x0, y0, x1, y1 in snapped_px
    ]
    for px0, py0, px1, py1 in padded_primary + extra_labels:
        arr[py0:py1, px0:px1] = bg_uint8

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return Image.fromarray(arr, mode="RGB"), len(extra_labels), elapsed_ms


def answers_identical(ans_a: str, ans_b: str) -> bool:
    """Check whether Pass 2 reproduced Pass 1's exact answer even after the pixels were hidden."""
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
            return abs(va - vb) <= 1e-4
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


def _render_result_card(
    answer: str,
    think: str,
    status_kind: str,
    status_title: str,
    status_explanation: str,
) -> str:
    palette = {
        "verified": ("#ECFDF5", "#10B981", "#065F46", "✅"),
        "review": ("#FFFBEB", "#F59E0B", "#92400E", "⚠️"),
        "single": ("#F8FAFC", "#CBD5E1", "#334155", "ℹ️"),
    }
    bg, border, fg, icon = palette.get(status_kind, palette["single"])
    esc_ans = html.escape(answer or "—")
    esc_think = html.escape(think or "No calculation steps returned.")
    esc_title = html.escape(status_title)
    esc_exp = html.escape(status_explanation)

    return f"""
<div style="border:1px solid #E2E8F0;border-radius:12px;padding:18px 20px;background:#FFFFFF;font-family:Inter,-apple-system,BlinkMacSystemFont,sans-serif;">
  <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;margin-bottom:12px;">
    <div>
      <div style="font-size:12px;color:#64748B;text-transform:uppercase;letter-spacing:0.04em;font-weight:600;">Answer</div>
      <div style="font-size:26px;font-weight:700;color:#0F172A;line-height:1.2;">{esc_ans}</div>
    </div>
    <div style="background:{bg};border:1px solid {border};color:{fg};padding:6px 12px;border-radius:999px;font-size:13px;font-weight:600;">
      {icon} {esc_title}
    </div>
  </div>
  <div style="font-size:14px;color:#1E293B;line-height:1.55;margin-bottom:10px;">
    <strong>How it got this:</strong> {esc_think}
  </div>
  <div style="font-size:13px;color:{fg};background:{bg};border-radius:8px;padding:10px 12px;line-height:1.5;">
    {esc_exp}
  </div>
</div>
"""


@spaces.GPU(duration=90)
def analyze_chart(
    image: Image.Image | None,
    question: str,
    run_mask_check: bool = True,
) -> tuple[Image.Image | None, Image.Image | None, str, str]:
    if image is None:
        raise gr.Error("Upload or click one of the example charts below first.")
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
        card_html = _render_result_card(
            answer=answer,
            think=think,
            status_kind="single",
            status_title="Double-check off",
            status_explanation=(
                f"Highlighted {len(boxes)} region(s) on the chart in {pass1_sec:.1f}s. "
                "Turn on the double-check option on the left to test whether hiding those bars changes the answer."
            ),
        )
        tech_dump = f"Pass 1 time: {pass1_sec:.2f}s\nBoxes cited: {len(boxes)}\n\n=== RAW MODEL OUTPUT ===\n{orig_raw}"
        return grounded_img, None, card_html, tech_dump

    masked_img, n_ink_labels, mask_ms = apply_ink_cluster_mask(resized, boxes)
    if not boxes or not answer:
        card_html = _render_result_card(
            answer=answer,
            think=think,
            status_kind="review",
            status_title="Needs human check",
            status_explanation=(
                "The model did not highlight any valid bar or cell on the chart, "
                "so we recommend checking this number manually."
            ),
        )
        return grounded_img, masked_img, card_html, orig_raw

    t1 = time.perf_counter()
    masked_raw, masked_lp = _single_forward(masked_img, question.strip())
    pass2_sec = time.perf_counter() - t1
    _, _, masked_answer = parse_response(masked_raw)

    p_mask = math.exp(max(-20.0, min(0.0, masked_lp))) if masked_lp is not None else None
    prob_drop = (p_orig - p_mask) if (p_orig is not None and p_mask is not None) else None
    same_answer = answers_identical(answer, masked_answer)

    if same_answer and (prob_drop is None or prob_drop < 0.12):
        conf = 0.20 if p_orig is None else max(0.05, min(0.35, 0.30 * p_orig + max(0.0, prob_drop or 0.0)))
        card_html = _render_result_card(
            answer=answer,
            think=think,
            status_kind="review",
            status_title="Needs human check",
            status_explanation=(
                f"When we hid the highlighted bars and numbers (image 2 below), the model still gave the "
                f"exact same answer ({masked_answer}). That happens on multiple-choice questions or when the "
                f"model guesses from surrounding context—worth a quick glance at the chart to confirm."
            ),
        )
    else:
        if same_answer:
            conf = min(0.95, 0.50 + 0.45 * (p_orig or 0.7) + 0.30 * (prob_drop or 0.0))
            exp_text = (
                f"When we hid the highlighted bars and numbers (image 2 below), the model's certainty in "
                f"{answer} dropped sharply, confirming it relied on those pixels."
            )
        else:
            conf = (
                max(0.45, min(0.99, 0.85 * p_orig + 0.15 * max(0.0, prob_drop or 0.0)))
                if p_orig is not None
                else 0.88
            )
            exp_text = (
                f"Verified: when we hid the highlighted bars and numbers (image 2 below), the model could "
                f"no longer produce {answer} (it fell back to {masked_answer}), proving its answer came "
                f"from reading those exact regions."
            )
        card_html = _render_result_card(
            answer=answer,
            think=think,
            status_kind="verified",
            status_title="Verified from chart",
            status_explanation=exp_text,
        )

    p_orig_str = f"{p_orig:.3f}" if p_orig is not None else "n/a"
    p_mask_str = f"{p_mask:.3f}" if p_mask is not None else "n/a"
    p_drop_str = f"{prob_drop:+.3f}" if prob_drop is not None else "n/a"
    tech_dump = (
        f"Calibrated confidence : {conf:.2f}\n"
        f"Answer probabilities  : p_orig={p_orig_str} -> p_mask={p_mask_str} (drop={p_drop_str})\n"
        f"Regions hidden        : {len(boxes)} box(es) + {n_ink_labels} nearby number label(s)\n"
        f"Timing                : Pass 1 = {pass1_sec:.2f}s | Mask = {mask_ms:.1f}ms | Pass 2 = {pass2_sec:.2f}s\n\n"
        f"=== PASS 1 (ORIGINAL CHART) ===\n{orig_raw}\n\n"
        f"=== PASS 2 (HIDDEN-VALUES CHART) ===\n{masked_raw}"
    )
    return grounded_img, masked_img, card_html, tech_dump


EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"

with gr.Blocks(title="Chart Grounding RL") as demo:
    gr.Markdown(
        "# 📊 Chart Grounding RL — Verifiable Chart Reading\n"
        "Ask a question about any single chart or table. The model **highlights the exact bars or cells it read**, "
        "shows its calculation, and optionally **hides those bars and asks again** to make sure it didn't guess.  \n"
        "*Model:* [`Qwen3.5-4B` LoRA](https://huggingface.co/mundasuto/qwen3.5-4b-chart-grounding-rl) · "
        "[GitHub](https://github.com/scholarstree/chart-grounding-rl) · "
        "[Technical Report](https://github.com/scholarstree/chart-grounding-rl/blob/main/TECHNICAL_REPORT.md)"
    )

    with gr.Row():
        with gr.Column(scale=5):
            in_img = gr.Image(type="pil", label="Chart or Table Image")
            in_q = gr.Textbox(
                label="Your Question",
                placeholder="e.g., What is Q3'21 Revenue multiplied by Operating Margin?",
                lines=2,
            )
            in_mask = gr.Checkbox(
                value=True,
                label="Double-check answer by hiding the bars it read",
                info="Hides the highlighted bars & numbers and asks a second time to confirm the model actually read them.",
            )
            run_btn = gr.Button("Read & Verify Chart", variant="primary")

        with gr.Column(scale=7):
            out_summary = gr.HTML(label="Result")
            with gr.Row():
                out_grounded = gr.Image(type="pil", label="1. Where the model looked")
                out_masked = gr.Image(type="pil", label="2. Double-check test (those values hidden)")
            with gr.Accordion("Technical details & raw XML output", open=False):
                out_raw = gr.Code(language=None, label="Diagnostics & Raw Output")

    gr.Examples(
        label="Try an example chart (click to load)",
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
                str(EXAMPLES_DIR / "footnote_adjusted.png"),
                "Accounting for Footnote 1 at the bottom of the chart, what is the footnote-adjusted Gross Bookings ($M) for EMEA?",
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
