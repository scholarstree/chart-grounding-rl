"""Build the 2,400-Row Training Mix (400 Cold-Start SFT + 2,000 Perceptual Vision-GRPO).

Composition (exact 55% / 30% / 15% split in both SFT and GRPO):
  - 55% (1,320 rows: 220 SFT + 1,100 GRPO): omoured/RefChartQA train split (or Apache-2.0 charts via --apache-strict)
  - 30% (  720 rows: 120 SFT +   600 GRPO): 360 Counterfactual Matplotlib Twin pairs (60 SFT pairs + 300 GRPO pairs)
  - 15% (  360 rows:  60 SFT +   300 GRPO): Visual-table & document OCR replay
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from chart_grounding_rl.constants import (
    DEFAULT_BUNDLE_DIR,
    DEFAULT_HF_CACHE_DIR,
    PARQUET_COLUMNS,
    enforce_cpu_only,
)

enforce_cpu_only()

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from chart_grounding_rl.contract import (
    GroundingBox,
    extract_first_number,
    format_structured_output,
    pixel_box_to_norm1000,
)
from data_pipeline.synth_matplotlib_twins import synthesize_counterfactual_twins
from data_pipeline.synth_table_replay import build_table_replay_slice, resize_and_encode_pil


def convert_refchartqa_row(row: dict[str, Any], split_label: str, source_label: str) -> dict[str, Any] | None:
    """Convert an omoured/RefChartQA row (with pixel x,y,w,h grounding_bboxes) to canonical schema."""
    pil_img = row.get("image")
    query = str(row.get("query") or "").strip()
    label_ans = str(row.get("label") or "").strip()
    raw_bboxes = row.get("grounding_bboxes") or []

    if pil_img is None or not query or not label_ans or not raw_bboxes:
        return None

    orig_w, orig_h = pil_img.size
    if orig_w <= 4 or orig_h <= 4:
        return None

    gt_boxes: list[GroundingBox] = []
    for idx, b in enumerate(raw_bboxes):
        if not isinstance(b, dict):
            continue
        bx = float(b.get("x", 0.0))
        by = float(b.get("y", 0.0))
        bw = float(b.get("w", 0.0))
        bh = float(b.get("h", 0.0))
        if bw <= 0.5 or bh <= 0.5:
            continue
        px0 = max(0.0, min(float(orig_w - 1), bx))
        py0 = max(0.0, min(float(orig_h - 1), by))
        px1 = max(px0 + 1.0, min(float(orig_w), bx + bw))
        py1 = max(py0 + 1.0, min(float(orig_h), by + bh))
        gt_boxes.append(
            pixel_box_to_norm1000((px0, py0, px1, py1), orig_w, orig_h, label=f"chart_evidence_{idx + 1}")
        )

    if not gt_boxes:
        return None

    png_bytes, w, h, sha256, phash = resize_and_encode_pil(pil_img)
    num_val = extract_first_number(label_ans)
    clean_num_check = (
        label_ans.replace(",", "").replace("$", "").replace("%", "").replace(".", "", 1).lstrip("-+")
    )
    if clean_num_check.isdigit() and num_val is not None:
        task_type = "numeric_qa"
    elif label_ans.lower() in ("yes", "no", "true", "false"):
        task_type = "tf"
    else:
        task_type = "exact_str"

    think = (
        f"Grounded {len(gt_boxes)} target chart element(s) relevant to '{query}' "
        f"and read the value '{label_ans}'."
    )
    return {
        "sample_id": f"{source_label}_{row.get('id', sha256[:12])}",
        "split": split_label,
        "source": source_label,
        "license": "CC-BY-4.0",
        "task_type": task_type,
        "twin_group_id": "",
        "twin_variant": "",
        "image_bytes": png_bytes,
        "image_width": w,
        "image_height": h,
        "image_sha256": sha256,
        "image_phash": phash,
        "question": query,
        "answer": label_ans,
        "numeric_value": num_val if task_type == "numeric_qa" else None,
        "gt_boxes_json": json.dumps([b.to_dict() for b in gt_boxes]),
        "has_gt_boxes": True,
        "gold_response": format_structured_output(gt_boxes, think, label_ans),
        "metadata_json": json.dumps({"refchartqa_type": str(row.get("type", ""))}),
    }


def stream_refchartqa_train(target_count: int = 1320) -> list[dict[str, Any]]:
    """Stream numeric & multi-element grounded chart queries from omoured/RefChartQA train split."""
    from datasets import load_dataset

    ds = load_dataset(
        "omoured/RefChartQA",
        split="train",
        streaming=True,
        cache_dir=str(DEFAULT_HF_CACHE_DIR),
    )
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for raw in ds:
        if len(rows) >= target_count:
            break
        rid = str(raw.get("id", ""))
        if rid in seen_ids:
            continue
        converted = convert_refchartqa_row(raw, split_label="train_pool", source_label="refchartqa_train")
        if converted is None:
            continue
        # Prefer numeric_qa and multi-box comparative queries (allow up to 15% boolean/categorical)
        if converted["task_type"] != "numeric_qa" and len(rows) % 7 != 0:
            continue
        seen_ids.add(rid)
        rows.append(converted)

    return rows


def write_canonical_parquet(rows: list[dict[str, Any]], out_path: Path, split_name: str) -> None:
    """Write rows with strict column order and explicit PyArrow types."""
    normalized: list[dict[str, Any]] = []
    for r in rows:
        item = {col: r.get(col) for col in PARQUET_COLUMNS}
        item["split"] = split_name
        if item["numeric_value"] is not None:
            item["numeric_value"] = float(item["numeric_value"])
        normalized.append(item)

    schema = pa.schema(
        [
            ("sample_id", pa.string()),
            ("split", pa.string()),
            ("source", pa.string()),
            ("license", pa.string()),
            ("task_type", pa.string()),
            ("twin_group_id", pa.string()),
            ("twin_variant", pa.string()),
            ("image_bytes", pa.binary()),
            ("image_width", pa.int32()),
            ("image_height", pa.int32()),
            ("image_sha256", pa.string()),
            ("image_phash", pa.string()),
            ("question", pa.string()),
            ("answer", pa.string()),
            ("numeric_value", pa.float64()),
            ("gt_boxes_json", pa.string()),
            ("has_gt_boxes", pa.bool_()),
            ("gold_response", pa.string()),
            ("metadata_json", pa.string()),
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(normalized, schema=schema)
    pq.write_table(table, out_path, compression="zstd")


def build_and_save_train_mix(
    bundle_dir: Path = DEFAULT_BUNDLE_DIR,
    apache_strict: bool = False,
    scale_factor: float = 1.0,
    max_workers: int = 8,
    seed: int = 42,
) -> dict[str, int]:
    """Build sft_400.parquet and grpo_2000.parquet (2,400 total rows at scale_factor=1.0)."""
    n_real = max(2, round(1320 * scale_factor))
    n_twin_pairs = max(2, round(360 * scale_factor))
    n_replay = max(2, round(360 * scale_factor))

    n_sft_real = max(1, round(220 * scale_factor))
    n_sft_twin_pairs = max(1, round(60 * scale_factor))
    n_sft_replay = max(1, round(60 * scale_factor))

    if apache_strict:
        real_rows = synthesize_counterfactual_twins(
            num_pairs=n_real // 2,
            split_mode="train",
            seed_offset=300_000,
            max_workers=max_workers,
        )
        for r in real_rows:
            r["source"] = "synth_apache_chart"
            r["sample_id"] = "apache_" + r["sample_id"]
    else:
        real_rows = stream_refchartqa_train(target_count=n_real)

    twin_rows = synthesize_counterfactual_twins(
        num_pairs=n_twin_pairs,
        split_mode="train",
        seed_offset=100_000,
        max_workers=max_workers,
    )
    replay_rows = build_table_replay_slice(
        total_rows=n_replay,
        split_mode="train",
        apache_strict=apache_strict,
    )

    rng = np.random.default_rng(seed)

    # Keep counterfactual twin pairs (2 consecutive rows A, B) intact within SFT vs GRPO
    sft_rows = (
        real_rows[:n_sft_real]
        + twin_rows[: n_sft_twin_pairs * 2]
        + replay_rows[:n_sft_replay]
    )
    grpo_rows = (
        real_rows[n_sft_real:]
        + twin_rows[n_sft_twin_pairs * 2 :]
        + replay_rows[n_sft_replay:]
    )

    sft_perm = rng.permutation(len(sft_rows))
    grpo_perm = rng.permutation(len(grpo_rows))
    sft_shuffled = [sft_rows[int(i)] for i in sft_perm]
    grpo_shuffled = [grpo_rows[int(i)] for i in grpo_perm]

    sft_path = bundle_dir / "sft_400.parquet"
    grpo_path = bundle_dir / "grpo_2000.parquet"
    write_canonical_parquet(sft_shuffled, sft_path, split_name="sft")
    write_canonical_parquet(grpo_shuffled, grpo_path, split_name="grpo")

    return {
        "sft_rows": len(sft_shuffled),
        "grpo_rows": len(grpo_shuffled),
        "real_chart_rows": len(real_rows),
        "twin_chart_rows": len(twin_rows),
        "table_replay_rows": len(replay_rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 2,400-row SFT + Vision-GRPO training Parquets")
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--apache-strict", action="store_true", help="Use 100% Apache-2.0 synthetic charts/tables")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()

    stats = build_and_save_train_mix(
        bundle_dir=args.bundle_dir,
        apache_strict=args.apache_strict,
        max_workers=args.max_workers,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
