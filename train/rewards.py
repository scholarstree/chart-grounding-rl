"""Multi-objective verifiable reward functions for Perceptual Vision-GRPO (100% pure CPU, <1 ms).

Implements:
  1. R_spatial : Hungarian bipartite matched IoU + center-point-in-box reward on [0, 1000]^4 boxes.
  2. R_acc     : 1% strict / 5% relaxed numeric relative-error reward + normalized categorical exact match.
  3. R_fmt_len : Strict 3-tag XML + valid integer box reward with anti-rambling linear decay (>120..220 tokens).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from chart_grounding_rl.constants import THINK_IDEAL_MAX_TOKENS, THINK_PENALTY_MAX_TOKENS
from chart_grounding_rl.contract import (
    GroundingBox,
    ParsedModelOutput,
    extract_first_number,
    normalize_categorical_answer,
    parse_grounding_json,
    parse_structured_output,
)

IOU_WEIGHT = 0.75
CENTER_BONUS_WEIGHT = 0.25
MAX_CONTAINMENT_AREA_FRACTION = 0.15


def compute_box_iou(box_a: GroundingBox, box_b: GroundingBox) -> float:
    """Compute exact 2D Intersection-over-Union for two [0, 1000]^4 bounding boxes."""
    ix0 = max(box_a.x0, box_b.x0)
    iy0 = max(box_a.y0, box_b.y0)
    ix1 = min(box_a.x1, box_b.x1)
    iy1 = min(box_a.y1, box_b.y1)

    iw = max(0, ix1 - ix0)
    ih = max(0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0

    union = box_a.area + box_b.area - inter
    if union <= 0:
        return 0.0
    return float(inter) / float(union)


def compute_center_in_box_bonus(pred_box: GroundingBox, gt_box: GroundingBox) -> float:
    """Center-point-in-box dense gradient bonus for thin vertical bars & small line markers.

    - Returns 1.0 if pred_box's center falls inside gt_box.
    - Returns 0.5 if gt_box's center falls inside pred_box AND pred_box area <= 15% of image
      (preventing degenerate full-image box hacking while giving early RL gradients on 6px thin bars).
    - Returns 0.0 otherwise.
    """
    pcx, pcy = pred_box.center
    if gt_box.x0 <= pcx <= gt_box.x1 and gt_box.y0 <= pcy <= gt_box.y1:
        return 1.0

    if pred_box.area_fraction <= MAX_CONTAINMENT_AREA_FRACTION:
        gcx, gcy = gt_box.center
        if pred_box.x0 <= gcx <= pred_box.x1 and pred_box.y0 <= gcy <= pred_box.y1:
            return 0.5

    return 0.0


def hungarian_match_boxes(
    pred_boxes: list[GroundingBox],
    gt_boxes: list[GroundingBox],
    include_center_bonus: bool = True,
) -> tuple[float, float]:
    """Compute optimal bipartite matching between predicted and ground-truth boxes.

    Returns:
      (mean_spatial_reward, mean_matched_iou) both normalized by max(len(pred_boxes), len(gt_boxes))
      so over-predicting spurious boxes or under-predicting required evidence boxes is penalized.
    """
    if not gt_boxes or not pred_boxes:
        return 0.0, 0.0

    n_pred = len(pred_boxes)
    n_gt = len(gt_boxes)
    score_matrix = np.zeros((n_pred, n_gt), dtype=np.float64)
    iou_matrix = np.zeros((n_pred, n_gt), dtype=np.float64)

    for i, p_box in enumerate(pred_boxes):
        for j, g_box in enumerate(gt_boxes):
            iou = compute_box_iou(p_box, g_box)
            iou_matrix[i, j] = iou
            if include_center_bonus:
                c_bonus = compute_center_in_box_bonus(p_box, g_box)
                score_matrix[i, j] = IOU_WEIGHT * iou + CENTER_BONUS_WEIGHT * c_bonus
            else:
                score_matrix[i, j] = iou

    row_ind, col_ind = linear_sum_assignment(-score_matrix)
    denom = float(max(n_pred, n_gt))
    mean_spatial = float(score_matrix[row_ind, col_ind].sum()) / denom
    mean_iou = float(iou_matrix[row_ind, col_ind].sum()) / denom
    return mean_spatial, mean_iou


def compute_spatial_reward(
    parsed: ParsedModelOutput | str,
    gt_boxes: list[GroundingBox] | str,
) -> float:
    """Compute R_spatial in [0.0, 1.0]."""
    out = parse_structured_output(parsed) if isinstance(parsed, str) else parsed
    if isinstance(gt_boxes, str):
        gt_list, _, _ = parse_grounding_json(gt_boxes)
    else:
        gt_list = gt_boxes

    if not gt_list:
        return 1.0 if len(out.boxes) > 0 and out.all_coords_valid_ints else 0.0
    if not out.boxes:
        return 0.0

    spatial_score, _ = hungarian_match_boxes(out.boxes, gt_list, include_center_bonus=True)
    return spatial_score


def compute_numeric_relative_error(pred_val: float, gold_val: float) -> float:
    """Compute relative error |pred - gold| / max(|gold|, 1e-6), handling zero targets cleanly."""
    if abs(gold_val) < 1e-9:
        return abs(pred_val - gold_val)
    return abs(pred_val - gold_val) / abs(gold_val)


def compute_accuracy_reward(
    pred_answer: str,
    gold_answer: str,
    task_type: str = "numeric_qa",
) -> float:
    """Compute R_acc:
    - Numeric: 1.0 if rel_err <= 1% (strict), 0.5 if rel_err <= 5% (relaxed), 0.0 otherwise.
    - Categorical / MC / TF: 1.0 on normalized exact match, 0.0 otherwise.
    """
    pred_clean = pred_answer.strip()
    gold_clean = gold_answer.strip()
    if not pred_clean or not gold_clean:
        return 0.0

    if task_type == "numeric_qa":
        gold_num = extract_first_number(gold_clean)
        pred_num = extract_first_number(pred_clean)
        if gold_num is not None and pred_num is not None:
            rel_err = compute_numeric_relative_error(pred_num, gold_num)
            if rel_err <= 0.01 + 1e-12:
                return 1.0
            if rel_err <= 0.05 + 1e-12:
                return 0.5
            return 0.0

    if normalize_categorical_answer(pred_clean) == normalize_categorical_answer(gold_clean):
        return 1.0

    # Fallback numeric check when task_type is unspecified/exact_str but both are pure numbers
    gold_num = extract_first_number(gold_clean)
    pred_num = extract_first_number(pred_clean)
    if (
        task_type not in ("mc", "tf")
        and gold_num is not None
        and pred_num is not None
        and normalize_categorical_answer(gold_clean).replace(".", "", 1).lstrip("-+").isdigit()
    ):
        rel_err = compute_numeric_relative_error(pred_num, gold_num)
        if rel_err <= 0.01 + 1e-12:
            return 1.0
        if rel_err <= 0.05 + 1e-12:
            return 0.5

    return 0.0


def compute_format_length_reward(parsed: ParsedModelOutput | str) -> float:
    """Compute R_fmt_len in [-0.5, 1.0].

    +1.0 if all 3 XML tags parse cleanly in order with valid integer [0, 1000]^4 boxes
    and <think> <= 120 tokens; linearly decays from +1.0 at 120 tokens down to -0.5 at >=220 tokens.
    Returns -0.5 if XML contract or integer coordinate bounds are violated.
    """
    out = parse_structured_output(parsed) if isinstance(parsed, str) else parsed
    if not out.is_strict_valid:
        return -0.5

    n_tok = out.think_token_count
    if n_tok <= THINK_IDEAL_MAX_TOKENS:
        return 1.0
    if n_tok >= THINK_PENALTY_MAX_TOKENS:
        return -0.5

    span = float(THINK_PENALTY_MAX_TOKENS - THINK_IDEAL_MAX_TOKENS)
    progress = float(n_tok - THINK_IDEAL_MAX_TOKENS) / span
    return 1.0 - 1.5 * progress


def compute_total_reward(
    raw_completion: str,
    gold_answer: str,
    gt_boxes: list[GroundingBox] | str,
    task_type: str = "numeric_qa",
    weights: tuple[float, float, float] = (0.80, 1.00, 0.25),
) -> dict[str, float]:
    """Compute decomposed and weighted total reward for a single rollout."""
    parsed = parse_structured_output(raw_completion)
    r_spatial = compute_spatial_reward(parsed, gt_boxes)
    r_acc = compute_accuracy_reward(parsed.answer, gold_answer, task_type=task_type)
    r_fmt = compute_format_length_reward(parsed)
    w_sp, w_ac, w_fm = weights
    r_total = w_sp * r_spatial + w_ac * r_acc + w_fm * r_fmt
    return {
        "r_spatial": r_spatial,
        "r_acc": r_acc,
        "r_fmt_len": r_fmt,
        "r_total": r_total,
    }


def _extract_completion_text(completion: Any) -> str:
    """Extract assistant completion string from TRL GRPOTrainer completion payloads."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            content = last.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return " ".join(
                    str(part.get("text", "")) for part in content if isinstance(part, dict)
                )
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion)


def trl_spatial_reward_func(
    completions: list[Any],
    gt_boxes_json: list[str],
    **kwargs: Any,
) -> list[float]:
    """TRL GRPOTrainer batch reward wrapper for R_spatial."""
    return [
        compute_spatial_reward(_extract_completion_text(comp), gt_json)
        for comp, gt_json in zip(completions, gt_boxes_json)
    ]


def trl_accuracy_reward_func(
    completions: list[Any],
    answer: list[str],
    task_type: list[str] | None = None,
    **kwargs: Any,
) -> list[float]:
    """TRL GRPOTrainer batch reward wrapper for R_acc."""
    t_types = task_type if task_type is not None else ["numeric_qa"] * len(completions)
    rewards: list[float] = []
    for comp, gold, t_type in zip(completions, answer, t_types):
        parsed = parse_structured_output(_extract_completion_text(comp))
        rewards.append(compute_accuracy_reward(parsed.answer, gold, task_type=t_type))
    return rewards


def trl_format_length_reward_func(
    completions: list[Any],
    **kwargs: Any,
) -> list[float]:
    """TRL GRPOTrainer batch reward wrapper for R_fmt_len."""
    return [compute_format_length_reward(_extract_completion_text(comp)) for comp in completions]
