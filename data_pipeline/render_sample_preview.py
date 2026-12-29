"""Render 10 Mandatory Local CPU Checkpoint PNGs with Overlaid Red [0, 1000]^4 Ground-Truth Boxes."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

from chart_grounding_rl.constants import DEFAULT_BUNDLE_DIR, enforce_cpu_only

enforce_cpu_only()

import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from chart_grounding_rl.contract import norm1000_to_pixel_box, parse_grounding_json


def _annotate_sample_card(row: dict[str, Any]) -> Image.Image:
    """Overlay crisp red [0, 1000]^4 ground-truth boxes + readable metadata banner."""
    base_img = Image.open(io.BytesIO(row["image_bytes"])).convert("RGB")
    w, h = base_img.size
    draw = ImageDraw.Draw(base_img)

    boxes, _, _ = parse_grounding_json(row["gt_boxes_json"])
    for idx, box in enumerate(boxes):
        px0, py0, px1, py1 = norm1000_to_pixel_box(box, w, h)
        draw.rectangle([px0, py0, px1, py1], outline=(220, 38, 38), width=3)
        tag = f"#{idx + 1} [{box.x0},{box.y0},{box.x1},{box.y1}]"
        ty = max(2, py0 - 14)
        draw.rectangle([px0, ty, min(w - 1, px0 + len(tag) * 6 + 6), ty + 13], fill=(220, 38, 38))
        draw.text((px0 + 3, ty + 1), tag, fill=(255, 255, 255))

    banner_h = 54
    canvas = Image.new("RGB", (w, h + banner_h), color=(248, 250, 252))
    canvas.paste(base_img, (0, banner_h))
    b_draw = ImageDraw.Draw(canvas)
    b_draw.line([(0, banner_h - 1), (w, banner_h - 1)], fill=(203, 213, 225), width=1)
    q_short = str(row["question"]).replace("\n", " ")[:92]
    b_draw.text(
        (10, 6),
        f"[{row['source']}] {row['sample_id']}  |  Gold Answer: {row['answer']}",
        fill=(15, 23, 42),
    )
    b_draw.text((10, 27), f"Q: {q_short}", fill=(51, 65, 85))
    return canvas


def generate_sample_previews(
    bundle_dir: Path = DEFAULT_BUNDLE_DIR,
    num_previews: int = 10,
) -> list[Path]:
    """Select 10 diverse grounded samples across Twins, RefChartQA, Financial Tables, and DocVQA."""
    preview_dir = bundle_dir / "sample_preview"
    preview_dir.mkdir(parents=True, exist_ok=True)

    sft_rows = pq.read_table(bundle_dir / "sft_400.parquet").to_pylist()
    grpo_rows = pq.read_table(bundle_dir / "grpo_2000.parquet").to_pylist()
    pool = [r for r in (sft_rows + grpo_rows) if r.get("has_gt_boxes")]

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _pick(predicate: Any, count: int) -> None:
        for r in pool:
            if len(selected) >= num_previews or count <= 0:
                break
            if r["sample_id"] in seen_ids:
                continue
            if predicate(r):
                selected.append(r)
                seen_ids.add(r["sample_id"])
                count -= 1

    # 1-2: Counterfactual Twin Pair (Chart_A and Chart_B side-by-side!)
    twin_groups: dict[str, list[dict[str, Any]]] = {}
    for r in pool:
        gid = r.get("twin_group_id", "")
        if gid:
            twin_groups.setdefault(gid, []).append(r)
    for gid, items in twin_groups.items():
        variants = {it["twin_variant"]: it for it in items}
        if "A" in variants and "B" in variants:
            meta = json.loads(variants["A"].get("metadata_json") or "{}")
            if meta.get("subtype") == "dual_axis_bar_line":
                selected.extend([variants["A"], variants["B"]])
                seen_ids.update([variants["A"]["sample_id"], variants["B"]["sample_id"]])
                break

    # 3: Stacked Waterfall Twin
    _pick(
        lambda r: json.loads(r.get("metadata_json") or "{}").get("subtype") == "stacked_waterfall",
        1,
    )
    # 4-5: 6pt Footnote-Adjusted Bar charts (<2% footnote bbox!)
    _pick(
        lambda r: json.loads(r.get("metadata_json") or "{}").get("subtype") == "footnote_adjusted_bar",
        2,
    )
    # 6-8: Real RefChartQA grounded charts
    _pick(lambda r: "refchartqa" in str(r.get("source", "")), 3)
    # 9: Headless Matplotlib Financial Schedule Table
    _pick(lambda r: "table_replay_synth" in str(r.get("source", "")), 1)
    # 10: Real DocVQA OCR-boxed document/table
    _pick(lambda r: "docvqa" in str(r.get("source", "")), 1)
    # Fill any remaining slots if --apache-strict was used
    _pick(lambda _: True, num_previews - len(selected))

    saved_paths: list[Path] = []
    index_manifest: list[dict[str, Any]] = []
    for idx, row in enumerate(selected[:num_previews], start=1):
        card = _annotate_sample_card(row)
        fname = f"preview_{idx:02d}_{row['source']}_{row['sample_id']}.png"
        fname = fname.replace("/", "_")
        out_path = preview_dir / fname
        card.save(out_path, format="PNG")
        saved_paths.append(out_path)
        index_manifest.append(
            {
                "preview_file": fname,
                "sample_id": row["sample_id"],
                "source": row["source"],
                "question": row["question"],
                "answer": row["answer"],
                "gt_boxes": json.loads(row["gt_boxes_json"]),
            }
        )

    (preview_dir / "preview_index.json").write_text(
        json.dumps(index_manifest, indent=2), encoding="utf-8"
    )
    return saved_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 10 bounding-box inspection PNGs")
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--num-previews", type=int, default=10)
    args = parser.parse_args()

    paths = generate_sample_previews(args.bundle_dir, num_previews=args.num_previews)
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
