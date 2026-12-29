"""Headless CPU Matplotlib Counterfactual Twin Synthesizer (0 MB VRAM).

Renders pixel-exact corporate chart twins (Chart_A, Chart_B) directly from the Agg RGBA canvas
buffer at max_side=768px so artist.get_window_extent(renderer) produces 1-pixel-exact [0, 1000]^4
bounding boxes with zero savefig crop drift.

Families:
  1. dual_axis_bar_line    : Primary metric bars (left axis) + margin/growth line markers (right axis).
  2. stacked_waterfall     : Multi-step financial bridge / waterfall bars (Base -> Deltas -> Final).
  3. footnote_adjusted_bar : Bar chart + <2% area 6.5pt footnote adjustment text artist.
"""

from __future__ import annotations

import hashlib
import io
import json
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from chart_grounding_rl.constants import enforce_cpu_only

enforce_cpu_only()

import imagehash
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from chart_grounding_rl.contract import (
    GroundingBox,
    clamp_valid_norm1000_box,
    format_structured_output,
    matplotlib_display_bbox_to_norm1000,
)

TRAIN_PALETTES = [
    ("#1E3A8A", "#D97706", "#F8FAFC"),
    ("#0F766E", "#DC2626", "#FFFFFF"),
    ("#3730A3", "#059669", "#F9FAFB"),
    ("#1D4ED8", "#B45309", "#FFFFFF"),
    ("#0369A1", "#9333EA", "#F8FAFC"),
]

EVAL_PALETTES = [
    ("#334155", "#E11D48", "#FFFFFF"),
    ("#166534", "#2563EB", "#FDFDFD"),
    ("#7C2D12", "#0284C7", "#FFFFFF"),
    ("#4C1D95", "#CA8A04", "#FAFAFA"),
]

PRIMARY_METRICS = [
    ("Revenue", "$M"),
    ("Operating Cash Flow", "$M"),
    ("Gross Bookings", "$M"),
    ("Segment Billings", "$M"),
    ("Annual Recurring Revenue", "$M"),
    ("Net Interest Income", "$M"),
]

SECONDARY_RATES = [
    ("Operating Margin", "%"),
    ("EBITDA Margin", "%"),
    ("Free Cash Flow Yield", "%"),
    ("Operating Expense Ratio", "%"),
]

DIVISIONS = [
    "North America",
    "EMEA",
    "APAC",
    "LatAm",
    "Enterprise Cloud",
    "Core Platform",
]


def _encode_canvas_to_png_and_hashes(fig: plt.Figure) -> tuple[bytes, int, int, str, str]:
    """Extract exact RGB pixels from already-drawn Agg canvas and compute SHA256 + 64-bit pHash."""
    canvas = fig.canvas
    w, h = canvas.get_width_height()
    rgba = np.asarray(canvas.buffer_rgba(), dtype=np.uint8)
    rgb = rgba[:, :, :3].copy()
    pil_img = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", compress_level=3)
    png_bytes = buf.getvalue()
    sha256 = hashlib.sha256(png_bytes).hexdigest()
    phash = str(imagehash.phash(pil_img, hash_size=16))
    return png_bytes, w, h, sha256, phash


def _artist_to_norm_box(artist: Any, renderer: Any, w: int, h: int, label: str) -> GroundingBox:
    ext = artist.get_window_extent(renderer=renderer)
    return matplotlib_display_bbox_to_norm1000(
        ext.x0, ext.y0, ext.x1, ext.y1, canvas_width=w, canvas_height=h, label=label
    )


def _data_point_to_norm_box(
    ax: Any,
    x_data: float,
    y_data: float,
    radius_px: float,
    w: int,
    h: int,
    label: str,
) -> GroundingBox:
    disp_x, disp_y = ax.transData.transform((x_data, y_data))
    box = matplotlib_display_bbox_to_norm1000(
        disp_x - radius_px,
        disp_y - radius_px,
        disp_x + radius_px,
        disp_y + radius_px,
        canvas_width=w,
        canvas_height=h,
        label=label,
    )
    return clamp_valid_norm1000_box(box.x0, box.y0, box.x1, box.y1, label=label)


def _render_dual_axis_single(
    periods: list[str],
    bars_vals: list[float],
    rate_vals: list[float],
    target_idx: int,
    compare_idx: int,
    query_kind: str,
    metric_name: str,
    metric_unit: str,
    rate_name: str,
    palette: tuple[str, str, str],
    title_prefix: str,
) -> dict[str, Any]:
    bar_color, line_color, bg_color = palette
    fig, ax1 = plt.subplots(figsize=(6.0, 4.25), dpi=128)
    fig.patch.set_facecolor(bg_color)
    ax1.set_facecolor(bg_color)
    fig.subplots_adjust(left=0.12, right=0.88, top=0.86, bottom=0.17)

    xs = np.arange(len(periods))
    bar_width = 0.42 if len(periods) <= 6 else 0.34
    bars = ax1.bar(xs, bars_vals, width=bar_width, color=bar_color, alpha=0.88, zorder=3)
    ax1.set_ylim(0, max(bars_vals) * 1.28)
    ax1.set_ylabel(f"{metric_name} ({metric_unit})", color=bar_color, fontsize=9, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(periods, fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    for idx, b in enumerate(bars):
        ax1.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + max(bars_vals) * 0.02,
            f"{bars_vals[idx]:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#1E293B",
        )

    ax2 = ax1.twinx()
    ax2.plot(xs, rate_vals, color=line_color, marker="o", markersize=6.5, linewidth=2.0, zorder=5)
    ax2.set_ylim(0, max(rate_vals) * 1.35)
    ax2.set_ylabel(f"{rate_name} (%)", color=line_color, fontsize=9, fontweight="bold")

    for idx, rv in enumerate(rate_vals):
        ax2.text(
            xs[idx],
            rv + max(rate_vals) * 0.04,
            f"{rv:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=line_color,
            fontweight="bold",
        )

    ax1.set_title(f"{title_prefix}: {metric_name} & {rate_name}", fontsize=10.5, fontweight="bold", pad=10)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    png_bytes, w, h, sha256, phash = _encode_canvas_to_png_and_hashes(fig)

    p_t = periods[target_idx]
    p_c = periods[compare_idx]
    if query_kind == "implied_product":
        b_val = bars_vals[target_idx]
        r_val = rate_vals[target_idx]
        ans_val = round(b_val * (r_val / 100.0), 2)
        gt_boxes = [
            _artist_to_norm_box(bars[target_idx], renderer, w, h, f"{p_t} {metric_name} bar"),
            _data_point_to_norm_box(ax2, float(xs[target_idx]), r_val, 10.0, w, h, f"{p_t} {rate_name} marker"),
        ]
        question = (
            f"Using both axes, what is the implied {rate_name.split()[0]} value ({metric_unit}) in {p_t} "
            f"(computed as {metric_name} multiplied by {rate_name})? Round to 2 decimal places."
        )
        think = (
            f"In {p_t}, the left-axis {metric_name} bar reads {b_val:.1f} {metric_unit} and the "
            f"right-axis {rate_name} marker reads {r_val:.1f}%. "
            f"Multiplying {b_val:.1f} * ({r_val:.1f} / 100) gives {ans_val:.2f}."
        )
    else:
        r_t = rate_vals[target_idx]
        r_c = rate_vals[compare_idx]
        ans_val = round(r_t - r_c, 2)
        gt_boxes = [
            _data_point_to_norm_box(ax2, float(xs[target_idx]), r_t, 10.0, w, h, f"{p_t} {rate_name} marker"),
            _data_point_to_norm_box(ax2, float(xs[compare_idx]), r_c, 10.0, w, h, f"{p_c} {rate_name} marker"),
        ]
        question = (
            f"On the right axis, what is the signed change in {rate_name} (in percentage points) "
            f"from {p_c} to {p_t} ({p_t} minus {p_c})?"
        )
        think = (
            f"Reading the right-axis {rate_name} line: {p_t} is {r_t:.1f}% and {p_c} is {r_c:.1f}%. "
            f"Subtracting {r_t:.1f} - {r_c:.1f} yields {ans_val:.2f} percentage points."
        )

    plt.close(fig)
    ans_str = f"{ans_val:.2f}"
    return {
        "image_bytes": png_bytes,
        "image_width": w,
        "image_height": h,
        "image_sha256": sha256,
        "image_phash": phash,
        "question": question,
        "answer": ans_str,
        "numeric_value": float(ans_val),
        "gt_boxes": gt_boxes,
        "gold_response": format_structured_output(gt_boxes, think, ans_str),
        "subtype": "dual_axis_bar_line",
    }


def _render_waterfall_single(
    steps: list[str],
    values: list[float],
    target_step_idx: int,
    palette: tuple[str, str, str],
    title_prefix: str,
) -> dict[str, Any]:
    base_color, _, bg_color = palette
    fig, ax = plt.subplots(figsize=(6.0, 4.25), dpi=128)
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)
    fig.subplots_adjust(left=0.12, right=0.95, top=0.86, bottom=0.20)

    # values = [start_base, delta_1, delta_2, delta_3, delta_4]; final = sum(values)
    final_total = round(sum(values), 1)
    all_labels = steps + ["Ending Total"]
    bottoms: list[float] = [0.0]
    heights: list[float] = [values[0]]
    colors: list[str] = [base_color]

    running = values[0]
    for dv in values[1:]:
        if dv >= 0:
            bottoms.append(running)
            heights.append(dv)
            colors.append("#16A34A")
        else:
            bottoms.append(running + dv)
            heights.append(abs(dv))
            colors.append("#DC2626")
        running = round(running + dv, 1)

    bottoms.append(0.0)
    heights.append(final_total)
    colors.append(base_color)

    xs = np.arange(len(all_labels))
    bars = ax.bar(xs, heights, bottom=bottoms, width=0.50, color=colors, alpha=0.90, zorder=3)
    max_top = max(b + h_val for b, h_val in zip(bottoms, heights))
    ax.set_ylim(0, max_top * 1.24)
    ax.set_xticks(xs)
    ax.set_xticklabels(all_labels, fontsize=7.8, rotation=12)
    ax.set_ylabel("Bridge Value ($M)", fontsize=9, fontweight="bold")
    ax.set_title(f"{title_prefix} Operating Bridge ($M)", fontsize=10.5, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    signed_vals = [values[0]] + values[1:] + [final_total]
    for idx, b in enumerate(bars):
        sv = signed_vals[idx]
        lbl = f"{sv:+.1f}" if 0 < idx < len(bars) - 1 else f"{sv:.1f}"
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            bottoms[idx] + heights[idx] + max_top * 0.02,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
        )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    png_bytes, w, h, sha256, phash = _encode_canvas_to_png_and_hashes(fig)

    step_name = all_labels[target_step_idx]
    delta_v = values[target_step_idx]
    share_pct = round((abs(delta_v) / final_total) * 100.0, 2)
    gt_boxes = [
        _artist_to_norm_box(bars[target_step_idx], renderer, w, h, f"{step_name} bridge bar"),
        _artist_to_norm_box(bars[-1], renderer, w, h, "Ending Total bar"),
    ]
    question = (
        f"In the waterfall bridge, the magnitude of '{step_name}' represents what percentage "
        f"of the 'Ending Total'? Give the numeric percentage rounded to 2 decimal places."
    )
    think = (
        f"'{step_name}' has magnitude {abs(delta_v):.1f} $M and 'Ending Total' is {final_total:.1f} $M. "
        f"Computing ({abs(delta_v):.1f} / {final_total:.1f}) * 100 gives {share_pct:.2f}%."
    )
    plt.close(fig)
    ans_str = f"{share_pct:.2f}"
    return {
        "image_bytes": png_bytes,
        "image_width": w,
        "image_height": h,
        "image_sha256": sha256,
        "image_phash": phash,
        "question": question,
        "answer": ans_str,
        "numeric_value": float(share_pct),
        "gt_boxes": gt_boxes,
        "gold_response": format_structured_output(gt_boxes, think, ans_str),
        "subtype": "stacked_waterfall",
    }


def _render_footnote_bar_single(
    categories: list[str],
    bar_vals: list[float],
    target_idx: int,
    adj_delta: float,
    adj_op: str,
    metric_name: str,
    palette: tuple[str, str, str],
    title_prefix: str,
) -> dict[str, Any]:
    bar_color, _, bg_color = palette
    fig, ax = plt.subplots(figsize=(6.0, 4.25), dpi=128)
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)
    fig.subplots_adjust(left=0.12, right=0.95, top=0.86, bottom=0.23)

    xs = np.arange(len(categories))
    # Narrow bars (width=0.24) exercise thin-bar spatial grounding
    bars = ax.bar(xs, bar_vals, width=0.28, color=bar_color, alpha=0.90, zorder=3)
    ax.set_ylim(0, max(bar_vals) * 1.26)
    ax.set_xticks(xs)
    ax.set_xticklabels(categories, fontsize=8.0)
    ax.set_ylabel(f"Reported {metric_name} ($M)", fontsize=9, fontweight="bold")
    ax.set_title(f"{title_prefix} Regional {metric_name} ($M)*", fontsize=10.5, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    for idx, b in enumerate(bars):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + max(bar_vals) * 0.02,
            f"{bar_vals[idx]:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    target_cat = categories[target_idx]
    if adj_op == "subtract":
        note_str = f"*Footnote 1: {target_cat} includes ${adj_delta:.1f}M discontinued items (subtract for continuing basis)."
        ans_val = round(bar_vals[target_idx] - adj_delta, 2)
        op_phrase = f"Subtracting {adj_delta:.1f} from {bar_vals[target_idx]:.1f}"
    else:
        note_str = f"*Footnote 1: {target_cat} excludes ${adj_delta:.1f}M deferred contract revenue (add for adjusted basis)."
        ans_val = round(bar_vals[target_idx] + adj_delta, 2)
        op_phrase = f"Adding {adj_delta:.1f} to {bar_vals[target_idx]:.1f}"

    footnote_artist = fig.text(0.12, 0.035, note_str, fontsize=6.5, color="#334155", style="italic")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    png_bytes, w, h, sha256, phash = _encode_canvas_to_png_and_hashes(fig)

    gt_boxes = [
        _artist_to_norm_box(bars[target_idx], renderer, w, h, f"{target_cat} bar"),
        _artist_to_norm_box(footnote_artist, renderer, w, h, "6pt adjustment footnote"),
    ]
    question = (
        f"Accounting for Footnote 1 at the bottom of the chart, what is the footnote-adjusted "
        f"{metric_name} ($M) for {target_cat}?"
    )
    think = (
        f"The reported {target_cat} bar is {bar_vals[target_idx]:.1f} $M. "
        f"Footnote 1 specifies ${adj_delta:.1f}M adjustment ({adj_op}). "
        f"{op_phrase} yields {ans_val:.2f} $M."
    )
    plt.close(fig)
    ans_str = f"{ans_val:.2f}"
    return {
        "image_bytes": png_bytes,
        "image_width": w,
        "image_height": h,
        "image_sha256": sha256,
        "image_phash": phash,
        "question": question,
        "answer": ans_str,
        "numeric_value": float(ans_val),
        "gt_boxes": gt_boxes,
        "gold_response": format_structured_output(gt_boxes, think, ans_str),
        "subtype": "footnote_adjusted_bar",
    }


def _generate_one_twin_pair(task: tuple[int, str, int]) -> list[dict[str, Any]]:
    """Worker entrypoint generating a Counterfactual Twin pair (Chart_A, Chart_B)."""
    pair_idx, split_mode, seed = task
    rng = np.random.default_rng(seed)
    is_eval = split_mode == "eval"
    palettes = EVAL_PALETTES if is_eval else TRAIN_PALETTES
    palette = palettes[pair_idx % len(palettes)]
    family_idx = pair_idx % 3

    title_prefix = (
        f"Series-E{pair_idx + 1:03d}" if is_eval else f"Cohort-T{pair_idx + 1:03d}"
    )
    group_id = f"twin_{split_mode}_{pair_idx:04d}"

    if family_idx == 0:
        n_p = 5 if not is_eval else 6
        start_yr = 2021 if is_eval else 2023
        periods = [f"Q{(k % 4) + 1}'{str(start_yr + k // 4)[-2:]}" for k in range(n_p)]
        bars_a = [round(float(v), 1) for v in rng.uniform(85.0, 260.0, size=n_p)]
        rates_a = [round(float(v), 1) for v in rng.uniform(11.0, 32.0, size=n_p)]
        t_idx = int(rng.integers(1, n_p))
        c_idx = int((t_idx - 1) % n_p)
        q_kind = "implied_product" if (pair_idx % 2 == 0) else "rate_delta"

        bars_b = list(bars_a)
        rates_b = list(rates_a)
        # Counterfactual twin mutation >= 22% shift on target bar & rate
        bars_b[t_idx] = round(bars_a[t_idx] * float(rng.choice([0.72, 1.31])), 1)
        rates_b[t_idx] = round(min(44.0, max(5.5, rates_a[t_idx] + float(rng.choice([-6.4, 7.2])))), 1)

        m_name, m_unit = PRIMARY_METRICS[pair_idx % len(PRIMARY_METRICS)]
        r_name, _ = SECONDARY_RATES[(pair_idx // 2) % len(SECONDARY_RATES)]

        res_a = _render_dual_axis_single(
            periods, bars_a, rates_a, t_idx, c_idx, q_kind, m_name, m_unit, r_name, palette, title_prefix
        )
        res_b = _render_dual_axis_single(
            periods, bars_b, rates_b, t_idx, c_idx, q_kind, m_name, m_unit, r_name, palette, title_prefix
        )
    elif family_idx == 1:
        if is_eval:
            steps = ["Prior Base", "Volume", "Price Mix", "New Markets", "FX Impact", "OpEx Savings"]
            vals_a = [
                round(float(rng.uniform(155.0, 250.0)), 1),
                round(float(rng.uniform(18.0, 46.0)), 1),
                round(float(rng.uniform(12.0, 34.0)), 1),
                round(float(rng.uniform(9.0, 28.0)), 1),
                round(float(rng.uniform(-29.0, -9.0)), 1),
                round(float(rng.uniform(10.0, 30.0)), 1),
            ]
            t_step = int(rng.integers(1, 6))
        else:
            steps = ["Prior Base", "Volume", "Price Mix", "FX Impact", "OpEx Savings"]
            vals_a = [
                round(float(rng.uniform(140.0, 240.0)), 1),
                round(float(rng.uniform(18.0, 48.0)), 1),
                round(float(rng.uniform(12.0, 36.0)), 1),
                round(float(rng.uniform(-28.0, -9.0)), 1),
                round(float(rng.uniform(10.0, 30.0)), 1),
            ]
            t_step = int(rng.integers(1, 5))
        vals_b = list(vals_a)
        vals_b[t_step] = round(vals_a[t_step] * float(rng.choice([0.58, 1.48])), 1)

        res_a = _render_waterfall_single(steps, vals_a, t_step, palette, title_prefix)
        res_b = _render_waterfall_single(steps, vals_b, t_step, palette, title_prefix)
    else:
        cats = DIVISIONS[:4] if not is_eval else DIVISIONS[:6]
        bars_a = [round(float(v), 1) for v in rng.uniform(65.0, 210.0, size=len(cats))]
        t_idx = int(rng.integers(0, len(cats)))
        adj_a = round(float(rng.uniform(7.5, 22.0)), 1)
        adj_op = "subtract" if (pair_idx % 2 == 0) else "add"

        bars_b = list(bars_a)
        bars_b[t_idx] = round(bars_a[t_idx] * float(rng.choice([0.68, 1.34])), 1)
        m_name, _ = PRIMARY_METRICS[pair_idx % len(PRIMARY_METRICS)]

        res_a = _render_footnote_bar_single(
            cats, bars_a, t_idx, adj_a, adj_op, m_name, palette, title_prefix
        )
        res_b = _render_footnote_bar_single(
            cats, bars_b, t_idx, adj_a, adj_op, m_name, palette, title_prefix
        )

    source_tag = "synth_twin_eval" if is_eval else "synth_matplotlib_twin"
    split_tag = "eval_grounded_stress" if is_eval else "train_pool"
    pair_rows: list[dict[str, Any]] = []
    for variant, rendered in (("A", res_a), ("B", res_b)):
        pair_rows.append(
            {
                "sample_id": f"{group_id}_{variant}",
                "split": split_tag,
                "source": source_tag,
                "license": "Apache-2.0",
                "task_type": "numeric_qa",
                "twin_group_id": group_id,
                "twin_variant": variant,
                "image_bytes": rendered["image_bytes"],
                "image_width": rendered["image_width"],
                "image_height": rendered["image_height"],
                "image_sha256": rendered["image_sha256"],
                "image_phash": rendered["image_phash"],
                "question": rendered["question"],
                "answer": rendered["answer"],
                "numeric_value": rendered["numeric_value"],
                "gt_boxes_json": json.dumps([b.to_dict() for b in rendered["gt_boxes"]]),
                "has_gt_boxes": True,
                "gold_response": rendered["gold_response"],
                "metadata_json": json.dumps({"subtype": rendered["subtype"]}),
            }
        )
    return pair_rows


def synthesize_counterfactual_twins(
    num_pairs: int,
    split_mode: str = "train",
    seed_offset: int | None = None,
    max_workers: int = 8,
) -> list[dict[str, Any]]:
    """Synthesize num_pairs (2 * num_pairs rows) across CPU worker processes."""
    if seed_offset is None:
        seed_offset = 900_000 if split_mode == "eval" else 100_000

    tasks = [(idx, split_mode, seed_offset + idx * 17) for idx in range(num_pairs)]
    rows: list[dict[str, Any]] = []
    if max_workers <= 1 or num_pairs <= 4:
        for t in tasks:
            rows.extend(_generate_one_twin_pair(t))
        return rows

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for pair_rows in pool.map(_generate_one_twin_pair, tasks, chunksize=8):
            rows.extend(pair_rows)
    return rows
