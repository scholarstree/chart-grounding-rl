"""Unit tests for TwSG XML output contract and deterministic RL reward functions (<1 ms CPU)."""

from __future__ import annotations

import time

import pytest

from chart_grounding_rl.contract import (
    GroundingBox,
    format_structured_output,
    matplotlib_display_bbox_to_norm1000,
    norm1000_to_pixel_box,
    parse_structured_output,
    pixel_box_to_norm1000,
)
from train.rewards import (
    compute_accuracy_reward,
    compute_box_iou,
    compute_center_in_box_bonus,
    compute_format_length_reward,
    compute_spatial_reward,
    compute_total_reward,
    trl_accuracy_reward_func,
    trl_format_length_reward_func,
    trl_spatial_reward_func,
)


def test_xml_contract_roundtrip_and_strict_validation() -> None:
    boxes = [
        GroundingBox(120, 250, 160, 780, label="2024 Revenue bar"),
        GroundingBox(132, 310, 148, 326, label="2024 Margin marker"),
    ]
    raw = format_structured_output(
        boxes=boxes,
        think="Revenue is 150.0 and margin is 20.0%, giving 30.0.",
        answer="30.0",
    )
    parsed = parse_structured_output(raw)
    assert parsed.is_strict_valid
    assert len(parsed.boxes) == 2
    assert parsed.boxes[0].as_list() == [120, 250, 160, 780]
    assert parsed.answer == "30.0"

    # Float coordinates violate strict integer requirement
    float_xml = (
        '<grounding>[{"box": [120.5, 250, 160, 780]}]</grounding>\n'
        "<think>Short trace.</think>\n<answer>30.0</answer>"
    )
    assert not parse_structured_output(float_xml).is_strict_valid
    assert compute_format_length_reward(float_xml) == -0.5

    # Out-of-bounds > 1000 or inverted x0 >= x1 rejected
    bad_xml = (
        '<grounding>[{"box": [500, 250, 400, 780]}]</grounding>\n'
        "<think>Short trace.</think>\n<answer>30.0</answer>"
    )
    assert not parse_structured_output(bad_xml).is_strict_valid
    assert compute_format_length_reward(bad_xml) == -0.5


def test_coordinate_transforms_and_matplotlib_y_flip() -> None:
    # Matplotlib display origin is bottom-left: y in [100, 500] on H=600 -> top-left py in [100, 500]
    # y in [450, 570] near top of figure on H=600 -> top-left py in [30, 150] -> norm [50, 250]
    box = matplotlib_display_bbox_to_norm1000(
        display_x0=200.0,
        display_y0=450.0,
        display_x1=400.0,
        display_y1=570.0,
        canvas_width=800,
        canvas_height=600,
        label="top_bar",
    )
    assert box.as_list() == [250, 50, 500, 250]
    px0, py0, px1, py1 = norm1000_to_pixel_box(box, 800, 600)
    assert (px0, py0, px1, py1) == (200, 30, 400, 150)

    # Degenerate 0-width pixel marker gets safely expanded to 1-unit valid box
    thin = pixel_box_to_norm1000((400.0, 300.0, 400.1, 300.1), width=800, height=600)
    assert 0 <= thin.x0 < thin.x1 <= 1000
    assert 0 <= thin.y0 < thin.y1 <= 1000


def test_spatial_hungarian_iou_and_thin_bar_center_bonus() -> None:
    gt = [GroundingBox(412, 285, 420, 740, label="thin_6px_bar")]
    # Exact match -> 1.0
    exact_xml = format_structured_output(gt, "Exact bar.", "42")
    assert compute_spatial_reward(exact_xml, gt) == pytest.approx(1.0)

    # Slightly shifted wider box containing thin bar's center (pure IoU small, center bonus active)
    near_box = [GroundingBox(398, 280, 434, 745, label="near")]
    near_iou = compute_box_iou(near_box[0], gt[0])
    c_bonus = compute_center_in_box_bonus(near_box[0], gt[0])
    assert c_bonus >= 0.5
    near_xml = format_structured_output(near_box, "Near bar.", "42")
    assert compute_spatial_reward(near_xml, gt) > 0.75 * near_iou

    # Anti-cheat: full-image box [0, 0, 1000, 1000] must NOT receive containment center bonus
    full_img = GroundingBox(0, 0, 1000, 1000, label="cheat")
    assert compute_center_in_box_bonus(full_img, gt[0]) == 0.0

    # Bipartite order invariance + over-prediction penalty
    gt_two = [GroundingBox(100, 200, 150, 700), GroundingBox(600, 300, 650, 700)]
    pred_reversed = [GroundingBox(600, 300, 650, 700), GroundingBox(100, 200, 150, 700)]
    rev_xml = format_structured_output(pred_reversed, "Two bars.", "10")
    assert compute_spatial_reward(rev_xml, gt_two) == pytest.approx(1.0)

    spurious = pred_reversed + [GroundingBox(800, 800, 900, 900)]
    spur_xml = format_structured_output(spurious, "Extra box.", "10")
    assert compute_spatial_reward(spur_xml, gt_two) == pytest.approx(2.0 / 3.0)


def test_numeric_and_categorical_accuracy_rewards() -> None:
    # Strict <= 1% -> 1.0; Relaxed <= 5% -> 0.5; > 5% -> 0.0
    assert compute_accuracy_reward("$1,005.0", "1000", task_type="numeric_qa") == 1.0
    assert compute_accuracy_reward("1035", "1000", task_type="numeric_qa") == 0.5
    assert compute_accuracy_reward("1080", "1000", task_type="numeric_qa") == 0.0
    assert compute_accuracy_reward("(12.4%)", "-12.4", task_type="numeric_qa") == 1.0

    # Multiple choice and boolean
    assert compute_accuracy_reward("B", "(B)", task_type="mc") == 1.0
    assert compute_accuracy_reward("C", "B", task_type="mc") == 0.0
    assert compute_accuracy_reward("Yes", "True", task_type="tf") == 1.0
    assert compute_accuracy_reward("False", "True", task_type="tf") == 0.0


def test_format_length_linear_decay_and_submillisecond_speed() -> None:
    box = [GroundingBox(100, 100, 200, 300, label="bar")]
    short_xml = format_structured_output(box, " ".join(["tok"] * 80), "15.2")
    mid_xml = format_structured_output(box, " ".join(["tok"] * 170), "15.2")
    long_xml = format_structured_output(box, " ".join(["tok"] * 250), "15.2")

    assert compute_format_length_reward(short_xml) == pytest.approx(1.0)
    # At 170 tokens (midpoint between 120 and 220), 1.0 - 1.5 * 0.5 = 0.25
    assert compute_format_length_reward(mid_xml) == pytest.approx(0.25)
    assert compute_format_length_reward(long_xml) == pytest.approx(-0.5)

    # Verify < 1 ms per rollout latency on CPU
    t0 = time.perf_counter()
    for _ in range(200):
        res = compute_total_reward(short_xml, "15.2", box, task_type="numeric_qa")
    elapsed_ms_per_rollout = ((time.perf_counter() - t0) * 1000.0) / 200.0
    assert res["r_total"] == pytest.approx(2.05)
    assert elapsed_ms_per_rollout < 1.0

    # Verify TRL conversational batch wrappers
    batch_comp = [[{"role": "assistant", "content": short_xml}]]
    assert trl_spatial_reward_func(batch_comp, ['[{"box": [100, 100, 200, 300]}]']) == [1.0]
    assert trl_accuracy_reward_func(batch_comp, ["15.2"], ["numeric_qa"]) == [1.0]
    assert trl_format_length_reward_func(batch_comp) == [1.0]
