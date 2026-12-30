"""Unit tests for ViEBench 4-Quadrant grader, Paired-Twin Acc+, and Counterfactual Pixel Masker."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image, ImageDraw

from chart_grounding_rl.constants import DEFAULT_RESULTS_DIR
from chart_grounding_rl.contract import GroundingBox, format_structured_output
from evals.metrics_viebench import (
    aggregate_eval_metrics,
    classify_viebench_quadrant,
    grade_single_prediction,
)
from evals.pixel_mask_probe import (
    apply_counterfactual_mask,
    crop_upscale_small_footnote,
    score_counterfactual_probe,
)
from evals.run_eval import MockSmokePredictor, evaluate_bundle


def _make_test_chart_png(width: int = 400, height: int = 300) -> bytes:
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Draw vivid blue bar in [100..160, 60..240] -> norm [250..400, 200..800]
    draw.rectangle([100, 60, 160, 240], fill=(20, 70, 220))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_viebench_four_quadrants_and_paired_twin_acc_plus() -> None:
    assert classify_viebench_quadrant(0.72, True) == "G+A+"
    assert classify_viebench_quadrant(0.15, True) == "G-A+"
    assert classify_viebench_quadrant(0.68, False) == "G+A-"
    assert classify_viebench_quadrant(0.00, False) == "G-A-"

    gt_json = json.dumps([{"label": "bar", "box": [250, 200, 400, 800]}])
    rows = [
        {
            "sample_id": "t1_A",
            "source": "twin",
            "task_type": "numeric_qa",
            "twin_group_id": "g1",
            "twin_variant": "A",
            "answer": "100",
            "has_gt_boxes": True,
            "gt_boxes_json": gt_json,
        },
        {
            "sample_id": "t1_B",
            "source": "twin",
            "task_type": "numeric_qa",
            "twin_group_id": "g1",
            "twin_variant": "B",
            "answer": "140",
            "has_gt_boxes": True,
            "gt_boxes_json": gt_json,
        },
        {
            "sample_id": "t2_A",
            "source": "twin",
            "task_type": "numeric_qa",
            "twin_group_id": "g2",
            "twin_variant": "A",
            "answer": "50",
            "has_gt_boxes": True,
            "gt_boxes_json": gt_json,
        },
        {
            "sample_id": "t2_B",
            "source": "twin",
            "task_type": "numeric_qa",
            "twin_group_id": "g2",
            "twin_variant": "B",
            "answer": "80",
            "has_gt_boxes": True,
            "gt_boxes_json": gt_json,
        },
    ]

    right_box = [GroundingBox(250, 200, 400, 800, label="bar")]
    wrong_box = [GroundingBox(10, 10, 50, 50, label="corner")]

    recs = [
        # G+A+ on g1_A
        grade_single_prediction(rows[0], format_structured_output(right_box, "ok", "100") + "<confidence>0.95</confidence>"),
        # G-A+ on g1_B (both g1_A and g1_B answered accurately -> Twin Acc+ passes g1!)
        grade_single_prediction(rows[1], format_structured_output(wrong_box, "lucky", "140") + "<confidence>0.90</confidence>"),
        # G+A- on g2_A (overconfident wrong -> ConfErr!)
        grade_single_prediction(rows[2], format_structured_output(right_box, "math err", "999") + "<confidence>0.92</confidence>"),
        # G-A- on g2_B (low confidence wrong)
        grade_single_prediction(rows[3], format_structured_output(wrong_box, "miss", "999") + "<confidence>0.30</confidence>"),
    ]

    agg = aggregate_eval_metrics(recs)
    assert agg["strict_acc"] == pytest.approx(0.50)
    assert agg["paired_twin_acc_plus"] == pytest.approx(0.50)
    assert agg["viebench"]["G+A+"] == pytest.approx(0.25)
    assert agg["viebench"]["G-A+"] == pytest.approx(0.25)
    assert agg["viebench"]["G+A-"] == pytest.approx(0.25)
    assert agg["viebench"]["G-A-"] == pytest.approx(0.25)
    # 1 of 2 wrong predictions had confidence > 0.80 -> ConfErr = 0.50
    assert agg["conf_err"] == pytest.approx(0.50)


def test_pixel_mask_probe_erases_bar_fast_and_flags_ungrounded_guesses() -> None:
    png_bytes = _make_test_chart_png()
    target_box = [GroundingBox(250, 200, 400, 800, label="blue_bar")]

    # Warm-up & speed check
    masked_bytes = apply_counterfactual_mask(png_bytes, target_box, mode="mean_fill")
    t0 = time.perf_counter()
    for _ in range(25):
        masked_bytes = apply_counterfactual_mask(png_bytes, target_box, mode="mean_fill")
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / 25.0
    assert avg_ms < 5.0  # Typically ~0.8-1.6 ms including PNG encode/decode

    orig_arr = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"))
    mask_arr = np.asarray(Image.open(io.BytesIO(masked_bytes)).convert("RGB"))
    # Pixels inside bar changed dramatically; pixels outside untouched
    assert np.abs(orig_arr[100:200, 110:150].astype(int) - mask_arr[100:200, 110:150].astype(int)).mean() > 80.0
    assert np.array_equal(orig_arr[10:40, 10:40], mask_arr[10:40, 10:40])

    # Small footnote (<2% area) triggers 2x upscale crop
    footnote_box = [GroundingBox(50, 920, 250, 960, label="6pt_footnote")]  # area = 200*40 / 1e6 = 0.008 < 0.02
    crop_bytes = crop_upscale_small_footnote(png_bytes, footnote_box)
    assert crop_bytes is not None

    # Grounded prediction changes when bar is erased -> AUTO_ACCEPT
    orig_xml = format_structured_output(target_box, "Read blue bar at 42.", "42")
    collapsed_xml = format_structured_output(target_box, "Bar erased.", "0")
    res_grounded = score_counterfactual_probe(orig_xml, collapsed_xml, orig_logprob=-0.05, masked_logprob=-1.5)
    assert res_grounded.status == "PIXEL_GROUNDED"
    assert res_grounded.action == "AUTO_ACCEPT"

    # Ungrounded shortcut guess repeats 42 with high prob even when cited region erased -> DEFER_TO_ANALYST
    res_ungrounded = score_counterfactual_probe(orig_xml, orig_xml, orig_logprob=-0.08, masked_logprob=-0.09)
    assert res_ungrounded.status == "UNGROUNDED_GUESS"
    assert res_ungrounded.action == "DEFER_TO_ANALYST"

    # Short horizontal bar box (stopping at 75% width) snaps to full bar edge + erases right-end value text
    hbar_img = Image.new("RGB", (500, 220), color=(255, 255, 255))
    hdraw = ImageDraw.Draw(hbar_img)
    hdraw.rectangle([50, 70, 380, 140], fill=(24, 145, 130))
    hdraw.text((390, 96), "0.48%", fill=(40, 40, 40))
    hbuf = io.BytesIO()
    hbar_img.save(hbuf, format="PNG")
    short_hbox = [GroundingBox(100, 318, 600, 636, label="short_hbar")]  # x1=300px, 80px short of 380px tip
    hmasked = np.asarray(Image.open(io.BytesIO(apply_counterfactual_mask(hbuf.getvalue(), short_hbox, mode="mean_fill"))))
    # Neither colored bar stub [310..375] nor right-hand label [390..420] remains dark/colored
    assert hmasked[80:130, 310:375].mean() > 245.0
    assert hmasked[92:115, 390:425].mean() > 245.0


def test_run_eval_blocks_fake_results_dir_and_runs_smoke_in_tmp(tmp_path: Path) -> None:
    png_bytes = _make_test_chart_png()
    row = {
        "sample_id": "s1",
        "split": "eval_grounded_stress",
        "source": "synth_twin_eval",
        "license": "Apache-2.0",
        "task_type": "numeric_qa",
        "twin_group_id": "",
        "twin_variant": "",
        "image_bytes": png_bytes,
        "image_width": 400,
        "image_height": 300,
        "image_sha256": "abc",
        "image_phash": "def",
        "question": "What is the blue bar value?",
        "answer": "42",
        "numeric_value": 42.0,
        "gt_boxes_json": json.dumps([{"label": "blue_bar", "box": [250, 200, 400, 800]}]),
        "has_gt_boxes": True,
        "gold_response": "",
        "metadata_json": "{}",
    }
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pq.write_table(pa.Table.from_pylist([row]), bundle_dir / "eval_grounded_stress.parquet")

    # Attempting to write MockSmokePredictor inside real results/ must raise ValueError
    with pytest.raises(ValueError, match="MockSmokePredictor cannot write inside results/"):
        evaluate_bundle(
            row_id="illegal_mock",
            model_label="mock",
            bundle_dir=bundle_dir,
            output_json=DEFAULT_RESULTS_DIR / "illegal_mock.json",
            predictor=MockSmokePredictor("oracle"),
        )

    # Writing to tmp_path works and verifies end-to-end counterfactual deferral pipeline
    out_oracle = tmp_path / "oracle_eval.json"
    summary_oracle = evaluate_bundle(
        row_id="smoke_oracle",
        model_label="mock_oracle",
        bundle_dir=bundle_dir,
        output_json=out_oracle,
        predictor=MockSmokePredictor("oracle"),
        enable_pixel_mask_probe=True,
    )
    assert summary_oracle["headline_metrics"]["grounded_G_plus_A_plus"] == 1.0
    assert summary_oracle["headline_metrics"]["deferral_rate"] == 0.0

    out_shortcut = tmp_path / "shortcut_eval.json"
    summary_shortcut = evaluate_bundle(
        row_id="smoke_shortcut",
        model_label="mock_shortcut",
        bundle_dir=bundle_dir,
        output_json=out_shortcut,
        predictor=MockSmokePredictor("shortcut_guesser"),
        enable_pixel_mask_probe=True,
    )
    assert summary_shortcut["headline_metrics"]["grounded_G_minus_A_plus"] == 1.0
    # Pixel-mask probe catches the ungrounded lucky guess and defers it!
    assert summary_shortcut["headline_metrics"]["deferral_rate"] == 1.0


def test_ink_cluster_masks_waterfall_top_and_horizontal_end_labels() -> None:
    """Ink-cluster masking erases dark text above a short floating bar and right of a horizontal bar."""
    img = Image.new("RGB", (400, 300), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    # 1. Short floating waterfall bar (wider than tall, narrow <18% width) + dark label above it
    draw.rectangle([220, 110, 260, 128], fill=(220, 38, 38))
    draw.rectangle([228, 92, 252, 102], fill=(20, 20, 20))  # simulated "-19.4" ink blob
    # 2. Wide horizontal bar (>=18% width) + dark label to the right
    draw.rectangle([40, 200, 240, 245], fill=(15, 118, 110))
    draw.rectangle([250, 216, 282, 228], fill=(30, 30, 30))  # simulated "0.48%" ink blob
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    boxes = [
        GroundingBox(550, 367, 650, 427, label="fx_impact"),
        GroundingBox(100, 667, 600, 817, label="mauritania"),
    ]
    masked_bytes = apply_counterfactual_mask(buf.getvalue(), boxes, mode="mean_fill", ink_cluster=True)
    mask_arr = np.asarray(Image.open(io.BytesIO(masked_bytes)).convert("RGB"))

    # Both simulated labels must be erased to near-white canvas (>240)
    assert mask_arr[92:102, 228:252].mean() > 240.0
    assert mask_arr[216:228, 250:282].mean() > 240.0
    # Unrelated corner stays untouched
    assert mask_arr[10:30, 10:30].mean() == 255.0
