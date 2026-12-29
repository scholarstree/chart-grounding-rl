"""Visual-Table & Document OCR Replay Engine (15% GRPO Replay + 200-Row Eval Retention Check).

Prevents the -7.6 pt visual-table forgetting drop identified in TwSG (arXiv:2608.22429) by mixing:
  1. Headless CPU Matplotlib corporate financial statement tables with exact cell [0, 1000]^4 boxes.
  2. Real scanned document/table VQA rows from nielsr/docvqa_1200_examples (train vs. test isolated).
"""

from __future__ import annotations

import hashlib
import io
import json
from typing import Any

from chart_grounding_rl.constants import DEFAULT_HF_CACHE_DIR, MAX_IMAGE_SIDE_PX, enforce_cpu_only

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
    extract_first_number,
    format_structured_output,
    matplotlib_display_bbox_to_norm1000,
)

LINE_ITEMS_TRAIN = [
    ("Subscription Revenue", "$M"),
    ("Transaction Fees", "$M"),
    ("Gross Profit", "$M"),
    ("R&D Expense", "$M"),
    ("General & Admin", "$M"),
    ("Operating Income", "$M"),
]

LINE_ITEMS_EVAL = [
    ("Advisory Revenue", "$M"),
    ("Custody & Clearing", "$M"),
    ("Net Revenue", "$M"),
    ("Technology Expense", "$M"),
    ("Compliance & Risk", "$M"),
    ("Pre-Tax Earnings", "$M"),
]


def resize_and_encode_pil(img: Image.Image, max_side: int = MAX_IMAGE_SIDE_PX) -> tuple[bytes, int, int, str, str]:
    """Resize PIL image so max(w, h) <= max_side (preserving aspect ratio) and return PNG bytes + hashes."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        w = max(1, round(w * scale))
        h = max(1, round(h * scale))
        rgb = rgb.resize((w, h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="PNG", compress_level=3)
    png_bytes = buf.getvalue()
    sha256 = hashlib.sha256(png_bytes).hexdigest()
    phash = str(imagehash.phash(rgb, hash_size=16))
    return png_bytes, w, h, sha256, phash


def _render_single_financial_table(idx: int, split_mode: str, seed: int) -> dict[str, Any]:
    """Render a crisp corporate financial schedule table with exact cell [0, 1000]^4 bounding boxes."""
    rng = np.random.default_rng(seed)
    is_eval = split_mode == "eval"
    items = LINE_ITEMS_EVAL if is_eval else LINE_ITEMS_TRAIN
    n_cols = 5 if is_eval else 4
    base_yr = 2020 if is_eval else 2022
    col_headers = [f"FY{base_yr + c}" for c in range(n_cols)]

    matrix = np.round(rng.uniform(32.0, 295.0, size=(len(items), n_cols)), 1)
    cell_text: list[list[str]] = []
    for r_i, (name, unit) in enumerate(items):
        row_strs = [f"{name} ({unit})"] + [f"{matrix[r_i, c_i]:,.1f}" for c_i in range(n_cols)]
        cell_text.append(row_strs)

    fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=128)
    bg = "#FFFFFF" if is_eval else "#F8FAFC"
    header_bg = "#1E293B" if is_eval else "#1E3A8A"
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    ax.axis("off")

    schedule_code = f"Schedule-E{idx + 1:03d}" if is_eval else f"Table-T{idx + 1:03d}"
    ax.set_title(
        f"{schedule_code}: Consolidated Financial Summary ($ Millions)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
        color="#0F172A",
    )

    col_labels = ["Line Item"] + col_headers
    col_widths = [0.34] + [0.13] * n_cols if is_eval else [0.38] + [0.14] * n_cols
    tbl = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        colWidths=col_widths,
        loc="center",
        cellLoc="right",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1.0, 1.55)

    for (r_idx, c_idx), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        if r_idx == 0:
            cell.set_facecolor(header_bg)
            cell.get_text().set_color("#FFFFFF")
            cell.get_text().set_weight("bold")
        else:
            if c_idx == 0:
                cell._loc = "left"
                cell.get_text().set_weight("bold")
            cell.set_facecolor("#FFFFFF" if r_idx % 2 == 1 else "#F1F5F9")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    w, h = fig.canvas.get_width_height()
    rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[:, :, :3].copy()
    pil_img = Image.fromarray(rgba, mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", compress_level=3)
    png_bytes = buf.getvalue()
    sha256 = hashlib.sha256(png_bytes).hexdigest()
    phash = str(imagehash.phash(pil_img, hash_size=16))

    target_r = int(rng.integers(0, len(items)))
    item_name, unit = items[target_r]

    if idx % 2 == 0:
        c1 = int(rng.integers(1, n_cols))
        val = float(matrix[target_r, c1])
        # Table cell coordinates: row 0 is header, so data row target_r is r_idx = target_r + 1; col 0 is Line Item
        cell_artist = tbl.get_celld()[(target_r + 1, c1 + 1)]
        row_hdr_artist = tbl.get_celld()[(target_r + 1, 0)]
        ext_val = cell_artist.get_window_extent(renderer=renderer)
        ext_hdr = row_hdr_artist.get_window_extent(renderer=renderer)
        gt_boxes = [
            matplotlib_display_bbox_to_norm1000(
                ext_val.x0, ext_val.y0, ext_val.x1, ext_val.y1, w, h, f"{item_name} {col_headers[c1]} cell"
            ),
            matplotlib_display_bbox_to_norm1000(
                ext_hdr.x0, ext_hdr.y0, ext_hdr.x1, ext_hdr.y1, w, h, f"{item_name} row label"
            ),
        ]
        question = f"According to the table, what was {item_name} ({unit}) in {col_headers[c1]}?"
        ans_str = f"{val:.1f}"
        think = f"Locating row '{item_name}' and column '{col_headers[c1]}', the cell value is {val:.1f} {unit}."
        num_val = val
    else:
        c_end = int(rng.integers(1, n_cols))
        c_start = c_end - 1
        v_end = float(matrix[target_r, c_end])
        v_start = float(matrix[target_r, c_start])
        diff = round(v_end - v_start, 2)
        ext_end = tbl.get_celld()[(target_r + 1, c_end + 1)].get_window_extent(renderer=renderer)
        ext_start = tbl.get_celld()[(target_r + 1, c_start + 1)].get_window_extent(renderer=renderer)
        gt_boxes = [
            matplotlib_display_bbox_to_norm1000(
                ext_end.x0, ext_end.y0, ext_end.x1, ext_end.y1, w, h, f"{item_name} {col_headers[c_end]} cell"
            ),
            matplotlib_display_bbox_to_norm1000(
                ext_start.x0, ext_start.y0, ext_start.x1, ext_start.y1, w, h, f"{item_name} {col_headers[c_start]} cell"
            ),
        ]
        question = (
            f"From the financial schedule, what is the signed change in {item_name} ({unit}) "
            f"from {col_headers[c_start]} to {col_headers[c_end]} ({col_headers[c_end]} minus {col_headers[c_start]})?"
        )
        ans_str = f"{diff:.1f}"
        think = (
            f"Row '{item_name}' shows {v_start:.1f} in {col_headers[c_start]} and {v_end:.1f} in {col_headers[c_end]}. "
            f"Computing {v_end:.1f} - {v_start:.1f} gives {diff:.1f} {unit}."
        )
        num_val = diff

    plt.close(fig)
    return {
        "sample_id": f"synth_table_{split_mode}_{idx:04d}",
        "split": "eval_table_retention" if is_eval else "train_pool",
        "source": "synth_financial_table_eval" if is_eval else "table_replay_synth",
        "license": "Apache-2.0",
        "task_type": "numeric_qa",
        "twin_group_id": "",
        "twin_variant": "",
        "image_bytes": png_bytes,
        "image_width": w,
        "image_height": h,
        "image_sha256": sha256,
        "image_phash": phash,
        "question": question,
        "answer": ans_str,
        "numeric_value": num_val,
        "gt_boxes_json": json.dumps([b.to_dict() for b in gt_boxes]),
        "has_gt_boxes": True,
        "gold_response": format_structured_output(gt_boxes, think, ans_str),
        "metadata_json": json.dumps({"subtype": "financial_schedule_table"}),
    }


def _convert_docvqa_bbox_to_norm1000(raw_bbox: list[float], orig_w: int, orig_h: int) -> GroundingBox:
    """Convert nielsr/docvqa_1200_examples OCR word bbox to [0, 1000]^4."""
    x0, y0, x1, y1 = [float(c) for c in raw_bbox]
    # nielsr/docvqa_1200_examples normalizes boxes to [0, 1000]; baseline-only OCR lines get ~14-unit height
    if max(x1, y1) <= 1000.5:
        if abs(y1 - y0) < 8.0:
            y0 = max(0.0, y0 - 7.0)
            y1 = min(1000.0, y1 + 7.0)
        return clamp_valid_norm1000_box(x0, y0, x1, y1, label="ocr_answer_span")
    nx0, ny0 = (x0 / orig_w) * 1000.0, (y0 / orig_h) * 1000.0
    nx1, ny1 = (x1 / orig_w) * 1000.0, (y1 / orig_h) * 1000.0
    if abs(ny1 - ny0) < 8.0:
        ny0 = max(0.0, ny0 - 7.0)
        ny1 = min(1000.0, ny1 + 7.0)
    return clamp_valid_norm1000_box(nx0, ny0, nx1, ny1, label="ocr_answer_span")


def _find_word_span_boxes(
    words: list[str],
    bboxes: list[list[float]],
    target_phrase: str,
    orig_w: int,
    orig_h: int,
) -> list[GroundingBox]:
    """Locate OCR word boxes matching target_phrase tokens (robust to character-offset 'start')."""
    if not words or not bboxes or not target_phrase.strip():
        return []
    n = min(len(words), len(bboxes))
    toks = [t.strip(".,:;()[]\"'").lower() for t in target_phrase.split() if t.strip(".,:;()[]\"'")]
    if not toks:
        return []
    norm_words = [str(w).strip(".,:;()[]\"'").lower() for w in words[:n]]

    m = len(toks)
    for i in range(n - m + 1):
        if all(norm_words[i + offset] == toks[offset] for offset in range(m)):
            span = [_convert_docvqa_bbox_to_norm1000(bboxes[i + offset], orig_w, orig_h) for offset in range(m)]
            return [
                clamp_valid_norm1000_box(
                    min(b.x0 for b in span),
                    min(b.y0 for b in span),
                    max(b.x1 for b in span),
                    max(b.y1 for b in span),
                    label="document_answer_field",
                )
            ]

    for i, nw in enumerate(norm_words):
        if nw and (toks[0] == nw or (len(toks[0]) >= 3 and toks[0] in nw)):
            return [_convert_docvqa_bbox_to_norm1000(bboxes[i], orig_w, orig_h)]
    return []


def stream_docvqa_rows(
    split: str,
    target_count: int,
    split_label: str,
) -> list[dict[str, Any]]:
    """Stream OCR-grounded document/table VQA rows from nielsr/docvqa_1200_examples."""
    from datasets import load_dataset

    ds = load_dataset(
        "nielsr/docvqa_1200_examples",
        split=split,
        streaming=True,
        cache_dir=str(DEFAULT_HF_CACHE_DIR),
    )
    collected: list[dict[str, Any]] = []
    for row in ds:
        if len(collected) >= target_count:
            break
        q_dict = row.get("query") or {}
        question = q_dict.get("en") if isinstance(q_dict, dict) else str(q_dict)
        answers = row.get("answers") or []
        if not question or not answers:
            continue
        ans_str = str(answers[0]).strip()
        if not ans_str or len(ans_str) > 64:
            continue

        pil_img = row["image"]
        orig_w, orig_h = pil_img.size
        bboxes = row.get("bounding_boxes") or []
        words = row.get("words") or []
        ans_info = row.get("answer") or {}
        matched_phrase = str(ans_info.get("matched_text") or ans_str)

        gt_boxes = _find_word_span_boxes(words, bboxes, matched_phrase, orig_w, orig_h)
        if not gt_boxes and matched_phrase != ans_str:
            gt_boxes = _find_word_span_boxes(words, bboxes, ans_str, orig_w, orig_h)
        if not gt_boxes:
            continue

        png_bytes, w, h, sha256, phash = resize_and_encode_pil(pil_img)
        num_val = extract_first_number(ans_str)
        is_pure_num = (
            num_val is not None
            and ans_str.replace(",", "").replace("$", "").replace("%", "").replace(".", "", 1).lstrip("-+").isdigit()
        )
        t_type = "numeric_qa" if is_pure_num else "exact_str"
        think = f"Located the target field in the document table reading '{ans_str}'."
        collected.append(
            {
                "sample_id": f"docvqa_{split}_{row['id']}",
                "split": split_label,
                "source": "docvqa_test" if split == "test" else "table_replay_docvqa",
                "license": "CC-BY-4.0",
                "task_type": t_type,
                "twin_group_id": "",
                "twin_variant": "",
                "image_bytes": png_bytes,
                "image_width": w,
                "image_height": h,
                "image_sha256": sha256,
                "image_phash": phash,
                "question": question.strip(),
                "answer": ans_str,
                "numeric_value": num_val if t_type == "numeric_qa" else None,
                "gt_boxes_json": json.dumps([b.to_dict() for b in gt_boxes]),
                "has_gt_boxes": True,
                "gold_response": format_structured_output(gt_boxes, think, ans_str),
                "metadata_json": json.dumps({"all_valid_answers": answers}),
            }
        )
    return collected


def build_table_replay_slice(
    total_rows: int = 360,
    split_mode: str = "train",
    apache_strict: bool = False,
) -> list[dict[str, Any]]:
    """Build 360-row training replay slice or 200-row held-out table retention eval slice."""
    seed_base = 800_000 if split_mode == "eval" else 500_000
    split_label = "eval_table_retention" if split_mode == "eval" else "train_pool"

    if apache_strict:
        return [
            _render_single_financial_table(i, split_mode=split_mode, seed=seed_base + i * 19)
            for i in range(total_rows)
        ]

    n_doc = total_rows // 2
    hf_split = "test" if split_mode == "eval" else "train"
    doc_rows = stream_docvqa_rows(split=hf_split, target_count=n_doc, split_label=split_label)
    n_synth = total_rows - len(doc_rows)
    synth_rows = [
        _render_single_financial_table(i, split_mode=split_mode, seed=seed_base + i * 19)
        for i in range(n_synth)
    ]
    return doc_rows + synth_rows
