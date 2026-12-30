"""Counterfactual Pixel-Mask Confidence Probe & Small-Footnote 2x Crop Helper (~6-13 ms CPU).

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
from scipy import ndimage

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


def _expand_label_aware_pixel_box(
    arr: np.ndarray,
    box: GroundingBox,
    bg_luma: float,
    dilate_top_norm: int = 38,
    dilate_right_norm: int = 95,
    dilate_side_norm: int = 8,
) -> tuple[int, int, int, int]:
    """Orientation- and label-aware box expansion in pixel coordinates (<1 ms CPU).

    - Vertical bars (h > 1.35 * w): searches upward halo for bar-top numeric labels.
    - Horizontal bars (w > 1.35 * h): searches rightward halo for bar-end numeric labels.
    - Compact boxes (markers/table cells): symmetric small pad.
    Uses dark-ink luminance thresholding inside the tip halo so adjacent numbers (e.g., 0.48%, 204.2)
    are enclosed cleanly without erasing unrelated neighboring bars.
    """
    h, w = arr.shape[:2]
    px0, py0, px1, py1 = norm1000_to_pixel_box(box, w, h)
    bw = max(1, px1 - px0)
    bh = max(1, py1 - py0)
    side_px = max(2, round((dilate_side_norm / 1000.0) * w))
    pad_y_px = max(2, round((dilate_side_norm / 2000.0) * h))

    nx0 = max(0, px0 - side_px)
    ny0 = max(0, py0 - pad_y_px)
    nx1 = min(w, px1 + side_px)
    ny1 = min(h, py1 + pad_y_px)

    ink_thresh = bg_luma * 0.78

    if bw > 1.35 * bh and (bw / float(w)) >= 0.18:
        # True horizontal bar (>=18% chart width): inspect rightward halo for bar-end values (e.g. "0.48%")
        halo_x0 = px1
        halo_x1 = min(w, px1 + round((dilate_right_norm / 1000.0) * w))
        halo_y0 = max(0, py0 - pad_y_px)
        halo_y1 = min(h, py1 + pad_y_px)
        if halo_x1 > halo_x0 and halo_y1 > halo_y0:
            patch = arr[halo_y0:halo_y1, halo_x0:halo_x1]
            luma = 0.299 * patch[..., 0] + 0.587 * patch[..., 1] + 0.114 * patch[..., 2]
            ink_cols = np.where((luma < ink_thresh).any(axis=0))[0]
            if ink_cols.size > 0:
                nx1 = min(w, halo_x0 + int(ink_cols[-1]) + 6)
            else:
                nx1 = min(w, px1 + max(side_px, round(0.03 * w)))
    else:
        # Vertical bar, short floating waterfall bar, or marker: inspect upward halo for bar-top values
        halo_y0 = max(0, py0 - round((dilate_top_norm / 1000.0) * h))
        halo_y1 = py0
        halo_x0 = max(0, px0 - side_px)
        halo_x1 = min(w, px1 + side_px)
        if halo_y1 > halo_y0 and halo_x1 > halo_x0:
            patch = arr[halo_y0:halo_y1, halo_x0:halo_x1]
            luma = 0.299 * patch[..., 0] + 0.587 * patch[..., 1] + 0.114 * patch[..., 2]
            ink_rows = np.where((luma < ink_thresh).any(axis=1))[0]
            if ink_rows.size > 0:
                ny0 = max(0, halo_y0 + int(ink_rows[0]) - 5)
            else:
                ny0 = max(0, py0 - round((dilate_top_norm / 1000.0) * h))

    return nx0, ny0, nx1, ny1


def snap_boxes_to_bar_edges(
    arr: np.ndarray,
    px_boxes: list[tuple[int, int, int, int]],
    bg_color: np.ndarray,
) -> list[tuple[int, int, int, int]]:
    """Expand predicted bar boxes along their primary axis so leftover same-color bar tips never remain."""
    h, w = arr.shape[:2]
    bg_i = bg_color.reshape(1, 1, 3).astype(np.int16)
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


def find_ink_cluster_label_boxes(
    arr: np.ndarray,
    px_boxes: list[tuple[int, int, int, int]],
    bg_luma: float,
) -> list[tuple[int, int, int, int]]:
    """Detect nearby printed numeric labels via dark-ink connected components (~1-12 ms CPU).

    Inspects a tight ROI around each predicted bar box (ignoring the bar interior itself),
    fuses horizontally adjacent characters into word/number blobs, and selects compact
    text-like clusters sitting above the bar top (vertical/waterfall/marker) or right of
    the bar end (wide horizontal bars).
    """
    h, w = arr.shape[:2]
    ink_thresh = bg_luma - 38.0
    gray = 0.299 * arr[..., 0].astype(np.float32) + 0.587 * arr[..., 1].astype(np.float32) + 0.114 * arr[..., 2].astype(np.float32)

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
            cw = cx1 - cx0
            ch = cy1 - cy0
            ink_px = int(np.sum(roi_ink[ys, xs] & (labeled[ys, xs] == idx)))
            fill_ratio = ink_px / float(max(1, cw * ch))

            if ink_px < 10 or ch > 34 or cw > 110:
                continue
            if fill_ratio > 0.72 and ch > 14:
                continue

            cx_mid = 0.5 * (cx0 + cx1)
            cy_mid = 0.5 * (cy0 + cy1)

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


def apply_counterfactual_mask(
    image_bytes: bytes,
    boxes: list[GroundingBox],
    mode: MaskMode = "gaussian_mean_blend",
    blur_radius: float = 14.0,
    dilate_top_norm: int = 42,
    dilate_right_norm: int = 95,
    dilate_side_norm: int = 8,
    ink_cluster: bool = True,
) -> bytes:
    """Deterministically mask out cited [0, 1000]^4 evidence boxes on CPU.

    When `ink_cluster=True` (default), discovers attached printed value labels via dark-ink
    connected components (handling vertical, horizontal, and short floating waterfall bars
    without extra ML models). Falls back to geometric label-aware dilation when False.
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    if not boxes:
        buf = io.BytesIO()
        img.save(buf, format="PNG", compress_level=1)
        return buf.getvalue()

    arr = np.asarray(img, dtype=np.uint8).copy()
    h, w = arr.shape[:2]
    # Use 92nd-percentile canvas brightness (clean chart background) instead of gray global mean
    bg_fill = np.percentile(arr.reshape(-1, 3), 92, axis=0).reshape(1, 1, 3).astype(np.float32)
    bg_luma = float(0.299 * bg_fill[0, 0, 0] + 0.587 * bg_fill[0, 0, 1] + 0.114 * bg_fill[0, 0, 2])

    blurred_arr: np.ndarray | None = None
    if mode in ("gaussian_blur", "gaussian_mean_blend"):
        blurred_arr = np.asarray(
            img.filter(ImageFilter.GaussianBlur(radius=blur_radius)),
            dtype=np.float32,
        )

    if ink_cluster:
        raw_px_boxes = [norm1000_to_pixel_box(b, w, h) for b in boxes]
        snapped_px_boxes = snap_boxes_to_bar_edges(arr, raw_px_boxes, bg_fill.reshape(3))
        extra_label_boxes = find_ink_cluster_label_boxes(arr, snapped_px_boxes, bg_luma=bg_luma)
        side_px = max(2, round((dilate_side_norm / 1000.0) * w))
        padded_primary = [
            (max(0, x0 - side_px), max(0, y0 - 2), min(w, x1 + side_px), min(h, y1 + 2))
            for x0, y0, x1, y1 in snapped_px_boxes
        ]
        mask_regions = padded_primary + extra_label_boxes
    else:
        mask_regions = [
            _expand_label_aware_pixel_box(
                arr,
                box,
                bg_luma=bg_luma,
                dilate_top_norm=dilate_top_norm,
                dilate_right_norm=dilate_right_norm,
                dilate_side_norm=dilate_side_norm,
            )
            for box in boxes
        ]

    for px0, py0, px1, py1 in mask_regions:
        if mode == "mean_fill":
            arr[py0:py1, px0:px1] = np.clip(np.round(bg_fill), 0, 255).astype(np.uint8)
        elif mode == "gaussian_blur" and blurred_arr is not None:
            arr[py0:py1, px0:px1] = np.clip(
                np.round(blurred_arr[py0:py1, px0:px1]), 0, 255
            ).astype(np.uint8)
        elif blurred_arr is not None:
            # Blend 90% clean canvas background + 10% heavy blur to erase bar height & digits cleanly
            patch = 0.90 * bg_fill + 0.10 * blurred_arr[py0:py1, px0:px1]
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
    p_orig: float | None = None
    if orig_logprob is not None and masked_logprob is not None:
        p_orig = math.exp(max(-20.0, min(0.0, orig_logprob)))
        p_mask = math.exp(max(-20.0, min(0.0, masked_logprob)))
        prob_drop = p_orig - p_mask
    elif orig_logprob is not None:
        p_orig = math.exp(max(-20.0, min(0.0, orig_logprob)))

    # Case 1: Answer stayed identical when cited bars/cells + labels were erased
    if unchanged:
        if prob_drop is not None and prob_drop >= min_prob_drop:
            conf = min(0.95, 0.50 + 0.45 * (p_orig or 0.7) + 0.30 * prob_drop)
            return CounterfactualProbeResult(
                status="PIXEL_GROUNDED",
                action="AUTO_ACCEPT",
                answer_unchanged=True,
                prob_drop=prob_drop,
                calibrated_confidence=conf,
                used_footnote_crop=used_footnote_crop,
            )
        low_conf = 0.20 if p_orig is None else max(0.05, min(0.35, 0.30 * p_orig + max(0.0, prob_drop or 0.0)))
        return CounterfactualProbeResult(
            status="UNGROUNDED_GUESS",
            action="DEFER_TO_ANALYST",
            answer_unchanged=True,
            prob_drop=prob_drop,
            calibrated_confidence=low_conf,
            used_footnote_crop=used_footnote_crop,
        )

    # Case 2: Erasing cited pixels changed/collapsed the answer -> causally dependent on cited pixels!
    if p_orig is not None:
        # Use continuous <answer>-token probability boosted by positive prob_drop for sharp AUROC ranking
        base_conf = max(0.45, min(0.99, 0.85 * p_orig + 0.15 * max(0.0, prob_drop or 0.0)))
    else:
        base_conf = 0.88 if parsed_orig.is_strict_valid else 0.72
    return CounterfactualProbeResult(
        status="PIXEL_GROUNDED",
        action="AUTO_ACCEPT",
        answer_unchanged=False,
        prob_drop=prob_drop,
        calibrated_confidence=base_conf,
        used_footnote_crop=used_footnote_crop,
    )
