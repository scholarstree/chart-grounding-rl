"""ViEBench 4-Quadrant Grounding Matrix, Paired-Twin Acc+, and Calibration Metrics (CPU-pure)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from chart_grounding_rl.contract import GroundingBox, parse_grounding_json, parse_structured_output
from train.rewards import compute_accuracy_reward, hungarian_match_boxes

VIEBENCH_IOU_THRESHOLD = 0.50
OVERCONFIDENCE_THRESHOLD = 0.80


@dataclass
class SampleEvalRecord:
    """Per-sample evaluation outcome."""

    sample_id: str
    source: str
    task_type: str
    twin_group_id: str
    twin_variant: str
    strict_correct: bool
    relaxed_correct: bool
    has_gt_boxes: bool
    matched_iou: float | None
    viebench_quadrant: str | None
    confidence: float
    deferred: bool
    format_valid: bool


def classify_viebench_quadrant(
    matched_iou: float,
    answer_correct: bool,
    iou_threshold: float = VIEBENCH_IOU_THRESHOLD,
) -> str:
    """Classify into ViEBench 4-Quadrant Grounding-vs-Answer matrix:
      - G+A+ : True Grounded Accuracy (IoU >= 0.5 and right answer)
      - G-A+ : Ungrounded Lucky Guess (IoU < 0.5 and right answer)
      - G+A- : Read/Math Error (IoU >= 0.5 and wrong answer)
      - G-A- : Total Failure (IoU < 0.5 and wrong answer)
    """
    grounded = matched_iou >= iou_threshold
    if grounded and answer_correct:
        return "G+A+"
    if (not grounded) and answer_correct:
        return "G-A+"
    if grounded and (not answer_correct):
        return "G+A-"
    return "G-A-"


def grade_single_prediction(
    sample_row: dict[str, Any],
    raw_output: str,
    override_confidence: float | None = None,
    deferred: bool = False,
    iou_threshold: float = VIEBENCH_IOU_THRESHOLD,
) -> SampleEvalRecord:
    """Deterministic single-sample grading (accuracy + ViEBench quadrant + calibration)."""
    parsed = parse_structured_output(raw_output)
    candidate_ans = parsed.answer if parsed.answer else raw_output.strip()
    r_acc = compute_accuracy_reward(
        candidate_ans,
        str(sample_row["answer"]),
        task_type=str(sample_row.get("task_type", "numeric_qa")),
    )
    strict_ok = r_acc >= 0.999
    relaxed_ok = r_acc >= 0.499

    has_gt = bool(sample_row.get("has_gt_boxes", False))
    gt_boxes: list[GroundingBox] = []
    if has_gt:
        gt_boxes, _, _ = parse_grounding_json(str(sample_row.get("gt_boxes_json", "[]")))
        if not gt_boxes:
            has_gt = False

    matched_iou: float | None = None
    quadrant: str | None = None
    if has_gt:
        _, matched_iou = hungarian_match_boxes(parsed.boxes, gt_boxes, include_center_bonus=False)
        quadrant = classify_viebench_quadrant(matched_iou, strict_ok, iou_threshold=iou_threshold)

    if override_confidence is not None:
        conf = max(0.0, min(1.0, float(override_confidence)))
    elif parsed.verbal_confidence is not None:
        conf = parsed.verbal_confidence
    else:
        conf = 0.85 if parsed.is_strict_valid else 0.50

    return SampleEvalRecord(
        sample_id=str(sample_row["sample_id"]),
        source=str(sample_row.get("source", "")),
        task_type=str(sample_row.get("task_type", "numeric_qa")),
        twin_group_id=str(sample_row.get("twin_group_id", "")),
        twin_variant=str(sample_row.get("twin_variant", "")),
        strict_correct=strict_ok,
        relaxed_correct=relaxed_ok,
        has_gt_boxes=has_gt,
        matched_iou=matched_iou,
        viebench_quadrant=quadrant,
        confidence=conf,
        deferred=deferred,
        format_valid=parsed.is_strict_valid,
    )


def compute_paired_twin_acc_plus(records: list[SampleEvalRecord]) -> float | None:
    """Paired-Twin Acc+: passes a twin group iff BOTH Chart_A and Chart_B are strictly accurate."""
    groups: dict[str, dict[str, bool]] = defaultdict(dict)
    for rec in records:
        if rec.twin_group_id and rec.twin_variant in ("A", "B"):
            groups[rec.twin_group_id][rec.twin_variant] = rec.strict_correct

    complete_pairs = [g for g in groups.values() if "A" in g and "B" in g]
    if not complete_pairs:
        return None
    both_correct = sum(1 for g in complete_pairs if g["A"] and g["B"])
    return float(both_correct) / float(len(complete_pairs))


def compute_selective_auroc(confidences: list[float], correctness: list[bool]) -> float | None:
    """Mann-Whitney U exact AUROC of confidence separating correct (1) vs. incorrect (0)."""
    pos = [c for c, ok in zip(confidences, correctness) if ok]
    neg = [c for c, ok in zip(confidences, correctness) if not ok]
    if not pos or not neg:
        return None

    pos_arr = np.asarray(pos, dtype=np.float64)[:, None]
    neg_arr = np.asarray(neg, dtype=np.float64)[None, :]
    wins = float((pos_arr > neg_arr).sum()) + 0.5 * float((pos_arr == neg_arr).sum())
    return wins / float(len(pos) * len(neg))


def compute_ece(confidences: list[float], correctness: list[bool], n_bins: int = 10) -> float:
    """Expected Calibration Error across uniform probability bins in [0, 1]."""
    if not confidences:
        return 0.0
    confs = np.asarray(confidences, dtype=np.float64)
    accs = np.asarray(correctness, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(confs))
    for b_idx in range(n_bins):
        lo, hi = bins[b_idx], bins[b_idx + 1]
        if b_idx == n_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        count = int(mask.sum())
        if count > 0:
            bin_acc = float(accs[mask].mean())
            bin_conf = float(confs[mask].mean())
            ece += (count / n) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_risk_coverage_curve(
    records: list[SampleEvalRecord],
    deferral_grid: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50),
) -> list[dict[str, float]]:
    """Compute Risk-Coverage points (Accuracy on Auto-Accepted Subset vs. % Deferred)."""
    if not records:
        return []
    # Sort ascending by confidence (deferred items always ranked lowest confidence first)
    ranked = sorted(records, key=lambda r: (0 if r.deferred else 1, r.confidence))
    n = len(ranked)
    curve: list[dict[str, float]] = []
    for d_rate in deferral_grid:
        n_defer = min(n - 1, round(d_rate * n))
        accepted = ranked[n_defer:]
        acc = sum(1 for r in accepted if r.strict_correct) / float(len(accepted))
        curve.append(
            {
                "deferral_rate": float(n_defer) / float(n),
                "coverage": float(len(accepted)) / float(n),
                "accepted_accuracy": acc,
                "risk": 1.0 - acc,
            }
        )
    return curve


def aggregate_eval_metrics(records: list[SampleEvalRecord]) -> dict[str, Any]:
    """Aggregate accuracy, ViEBench 4-Quadrant rates, Paired-Twin Acc+, ConfErr, and AUROC."""
    if not records:
        return {}

    n_total = float(len(records))
    strict_acc = sum(1 for r in records if r.strict_correct) / n_total
    relaxed_acc = sum(1 for r in records if r.relaxed_correct) / n_total
    fmt_valid_rate = sum(1 for r in records if r.format_valid) / n_total

    # Overconfident error rate (ConfErr: P(conf > 0.80 & not deferred | incorrect))
    wrong_records = [r for r in records if not r.strict_correct]
    if wrong_records:
        high_conf_wrong = sum(
            1
            for r in wrong_records
            if (not r.deferred) and (r.confidence > OVERCONFIDENCE_THRESHOLD)
        )
        conf_err = float(high_conf_wrong) / float(len(wrong_records))
    else:
        conf_err = 0.0

    accepted_records = [r for r in records if not r.deferred]
    accepted_acc = (
        sum(1 for r in accepted_records if r.strict_correct) / float(len(accepted_records))
        if accepted_records
        else 0.0
    )
    deferral_rate = 1.0 - (float(len(accepted_records)) / n_total)

    boxed = [r for r in records if r.has_gt_boxes and r.viebench_quadrant is not None]
    viebench: dict[str, float | None]
    if boxed:
        nb = float(len(boxed))
        viebench = {
            "G+A+": sum(1 for r in boxed if r.viebench_quadrant == "G+A+") / nb,
            "G-A+": sum(1 for r in boxed if r.viebench_quadrant == "G-A+") / nb,
            "G+A-": sum(1 for r in boxed if r.viebench_quadrant == "G+A-") / nb,
            "G-A-": sum(1 for r in boxed if r.viebench_quadrant == "G-A-") / nb,
            "mean_iou": float(np.mean([r.matched_iou for r in boxed if r.matched_iou is not None])),
        }
    else:
        viebench = {"G+A+": None, "G-A+": None, "G+A-": None, "G-A-": None, "mean_iou": None}

    confs = [0.0 if r.deferred else r.confidence for r in records]
    oks = [r.strict_correct for r in records]

    return {
        "n_samples": len(records),
        "strict_acc": strict_acc,
        "relaxed_acc": relaxed_acc,
        "format_valid_rate": fmt_valid_rate,
        "paired_twin_acc_plus": compute_paired_twin_acc_plus(records),
        "viebench": viebench,
        "conf_err": conf_err,
        "ece": compute_ece(confs, oks),
        "selective_auroc": compute_selective_auroc(confs, oks),
        "deferral_rate": deferral_rate,
        "accepted_subset_acc": accepted_acc,
        "risk_coverage_curve": compute_risk_coverage_curve(records),
    }
