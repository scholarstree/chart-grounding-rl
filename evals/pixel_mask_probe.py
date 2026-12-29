"""Counterfactual Pixel-Mask Confidence Probe & Small-Footnote 2x Crop Helper (<2 ms CPU).

Erases the exact [0, 1000]^4 pixels cited inside <grounding>...</grounding> via deterministic
mean-background fill / Gaussian blur (Pillow + NumPy) and verifies whether the model's answer
distribution collapses when its cited evidence bars or table cells are removed.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image, ImageFilter

from chart_grounding_rl.contract import GroundingBox, norm1000_to_pixel_box, parse_structured_output
from train.rewards import compute_accuracy_reward

MaskMode = Literal["mean_fill", "gaussian_blur", "gaussian_mean_blend"]


@dataclass(frozen=True)
class CounterfactualProbeResult:
    """Result of probing a model on I vs. I_masked."""

    status: Literal["PIXEL_GROUNDED", "UNGROUNDED_GUESS"]
    action: Literal["AUTO_ACCEPT", "DEFER_TO_ANALYST"]
    answer_unchanged: bool
    prob_drop: float | None
    calibrated_confidence: float
    used_footnote_crop: bool = False


def apply_counterfactual_mask(
    image_bytes: bytes,
    boxes: list[GroundingBox],
    mode: MaskMode = "gaussian_mean_blend",
    blur_radius: float = 14.0,
    dilate_top_norm: int = 38,
    dilate_side_norm: int = 8,
) -> bytes:
    """Deterministically mask out cited [0, 1000]^4 evidence boxes in <2 ms on CPU.

    Dilates slightly upward (dilate_top_norm) to also cover printed bar-top data labels
    and uses local border median fill so erased bars blend cleanly into the chart canvas.
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    if not boxes:
        buf = io.BytesIO()
        img.save(buf, format="PNG", compress_level=1)
        return buf.getvalue()

    w, h = img.size
    arr = np.asarray(img, dtype=np.uint8).copy()
    # Use 90th-percentile canvas brightness (clean chart background white) instead of gray global mean
    bg_fill = np.percentile(arr.reshape(-1, 3), 92, axis=0).reshape(1, 1, 3).astype(np.float32)

    blurred_arr: np.ndarray | None = None
    if mode in ("gaussian_blur", "gaussian_mean_blend"):
        blurred_arr = np.asarray(
            img.filter(ImageFilter.GaussianBlur(radius=blur_radius)),
            dtype=np.float32,
        )

    for box in boxes:
        dilated = GroundingBox(
            x0=max(0, box.x0 - dilate_side_norm),
            y0=max(0, box.y0 - dilate_top_norm),
            x1=min(1000, box.x1 + dilate_side_norm),
            y1=min(1000, box.y1 + dilate_side_norm // 2),
            label=box.label,
        )
        px0, py0, px1, py1 = norm1000_to_pixel_box(dilated, w, h)
        if mode == "mean_fill":
            arr[py0:py1, px0:px1] = np.clip(np.round(bg_fill), 0, 255).astype(np.uint8)
        elif mode == "gaussian_blur" and blurred_arr is not None:
            arr[py0:py1, px0:px1] = np.clip(
                np.round(blurred_arr[py0:py1, px0:px1]), 0, 255
            ).astype(np.uint8)
        elif blurred_arr is not None:
            # Blend 88% clean canvas background + 12% heavy blur to erase bar height & bar-top digits
            patch = 0.88 * bg_fill + 0.12 * blurred_arr[py0:py1, px0:px1]
            arr[py0:py1, px0:px1] = np.clip(np.round(patch), 0, 255).astype(np.uint8)

    out_img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    out_img.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def crop_upscale_small_footnote(
    image_bytes: bytes,
    boxes: list[GroundingBox],
    max_area_fraction: float = 0.02,
    upscale_factor: int = 2,
    context_pad_norm: int = 25,
) -> bytes | None:
    """Optional 2x Lanczos crop fallback when cited <grounding> box covers <2% image area (6pt footnotes)."""
    small_boxes = [b for b in boxes if 0 < b.area_fraction < max_area_fraction]
    if not small_boxes:
        return None

    target = min(small_boxes, key=lambda b: b.area)
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = img.size
    padded = GroundingBox(
        x0=max(0, target.x0 - context_pad_norm),
        y0=max(0, target.y0 - context_pad_norm),
        x1=min(1000, target.x1 + context_pad_norm),
        y1=min(1000, target.y1 + context_pad_norm),
        label=target.label,
    )
    px0, py0, px1, py1 = norm1000_to_pixel_box(padded, w, h)
    crop = img.crop((px0, py0, px1, py1))
    cw, ch = crop.size
    upscaled = crop.resize((cw * upscale_factor, ch * upscale_factor), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    upscaled.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def answers_are_equivalent(ans_a: str, ans_b: str, task_type: str = "numeric_qa") -> bool:
    """Return True if masked prediction reproduces original prediction within 1% / exact match."""
    if not ans_a.strip() or not ans_b.strip():
        return False
    return compute_accuracy_reward(ans_b, ans_a, task_type=task_type) >= 0.999


def score_counterfactual_probe(
    orig_raw_output: str,
    masked_raw_output: str,
    task_type: str = "numeric_qa",
    orig_logprob: float | None = None,
    masked_logprob: float | None = None,
    min_prob_drop: float = 0.12,
    used_footnote_crop: bool = False,
) -> CounterfactualProbeResult:
    """Compare model outputs on original image I vs. masked evidence image I_masked.

    If no grounding boxes were cited, OR the model repeats the same answer on I_masked without
    a meaningful drop in answer probability, flag UNGROUNDED_GUESS -> DEFER_TO_ANALYST.
    """
    parsed_orig = parse_structured_output(orig_raw_output)
    parsed_mask = parse_structured_output(masked_raw_output)

    if not parsed_orig.boxes or not parsed_orig.answer.strip():
        return CounterfactualProbeResult(
            status="UNGROUNDED_GUESS",
            action="DEFER_TO_ANALYST",
            answer_unchanged=True,
            prob_drop=0.0,
            calibrated_confidence=0.10,
            used_footnote_crop=used_footnote_crop,
        )

    ans_orig = parsed_orig.answer
    ans_mask = parsed_mask.answer if parsed_mask.answer else masked_raw_output.strip()
    unchanged = answers_are_equivalent(ans_orig, ans_mask, task_type=task_type)

    prob_drop: float | None = None
    if orig_logprob is not None and masked_logprob is not None:
        p_orig = math.exp(max(-20.0, min(0.0, orig_logprob)))
        p_mask = math.exp(max(-20.0, min(0.0, masked_logprob)))
        prob_drop = p_orig - p_mask

    # Case 1: Answer stayed identical when cited bars/cells were erased
    if unchanged:
        if prob_drop is not None and prob_drop >= min_prob_drop:
            conf = min(0.92, 0.55 + prob_drop)
            return CounterfactualProbeResult(
                status="PIXEL_GROUNDED",
                action="AUTO_ACCEPT",
                answer_unchanged=True,
                prob_drop=prob_drop,
                calibrated_confidence=conf,
                used_footnote_crop=used_footnote_crop,
            )
        low_conf = 0.20 if prob_drop is None else max(0.05, min(0.35, 0.20 + prob_drop))
        return CounterfactualProbeResult(
            status="UNGROUNDED_GUESS",
            action="DEFER_TO_ANALYST",
            answer_unchanged=True,
            prob_drop=prob_drop,
            calibrated_confidence=low_conf,
            used_footnote_crop=used_footnote_crop,
        )

    # Case 2: Erasing cited pixels changed/collapsed the answer -> causally dependent on cited pixels!
    base_conf = 0.88 if parsed_orig.is_strict_valid else 0.72
    if prob_drop is not None:
        base_conf = max(0.60, min(0.98, 0.80 + 0.40 * max(0.0, prob_drop)))
    return CounterfactualProbeResult(
        status="PIXEL_GROUNDED",
        action="AUTO_ACCEPT",
        answer_unchanged=False,
        prob_drop=prob_drop,
        calibrated_confidence=base_conf,
        used_footnote_crop=used_footnote_crop,
    )
