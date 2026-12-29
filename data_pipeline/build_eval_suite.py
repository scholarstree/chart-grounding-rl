"""Build Locked Held-Out Evaluation Suite (0% Overlap with Training).

Materializes:
  1. eval_finchart.parquet         : 500-row stratified slice (QA, MC, TF) from Tizzzzy/FinChart-Bench
     + finchart_full_cache.parquet : Full FinChart-Bench local Parquet cache (~3,545 unique images).
  2. eval_grounded_stress.parquet  : 200 RefChartQA test + 100 ChartX multi-axis/finance test
                                     + 100 held-out Counterfactual Matplotlib Twin pairs (200 images).
  3. eval_table_retention.parquet  : 200 visual-table & document OCR retention rows (100 DocVQA test + 100 financial tables).
"""

from __future__ import annotations

import argparse
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any

from chart_grounding_rl.constants import DEFAULT_BUNDLE_DIR, DEFAULT_HF_CACHE_DIR, enforce_cpu_only

enforce_cpu_only()

import numpy as np
from PIL import Image

from chart_grounding_rl.contract import extract_first_number
from data_pipeline.build_train_mix import convert_refchartqa_row, write_canonical_parquet
from data_pipeline.synth_matplotlib_twins import synthesize_counterfactual_twins
from data_pipeline.synth_table_replay import build_table_replay_slice, resize_and_encode_pil

_FINCHART_Q_SUFFIX_RE = re.compile(r"_q\d+(?=\.[^.]+$)", re.IGNORECASE)


def _resolve_finchart_image_path(repo_dir: Path, folder: str, img_name: str) -> Path | None:
    direct = repo_dir / folder / img_name
    if direct.exists():
        return direct
    stripped = _FINCHART_Q_SUFFIX_RE.sub("", img_name)
    alt = repo_dir / folder / stripped
    if alt.exists():
        return alt
    return None


def build_finchart_bench_eval(
    bundle_dir: Path = DEFAULT_BUNDLE_DIR,
    stratified_n: int = 500,
    cache_full: bool = True,
    seed: int = 42,
) -> dict[str, int]:
    """Download Tizzzzy/FinChart-Bench (235 MB), cache full Parquet, and extract 500-row stratified slice."""
    from huggingface_hub import snapshot_download

    local_repo = Path(
        snapshot_download(
            repo_id="Tizzzzy/FinChart-Bench",
            repo_type="dataset",
            cache_dir=str(DEFAULT_HF_CACHE_DIR),
        )
    )

    spec_map = [
        ("QA", "QA_data.json", "QA_images"),
        ("MC", "MC_data.json", "MC_images"),
        ("TF", "TF_data.json", "TF_images"),
    ]

    # Cache resized PNG bytes per unique image path so 3,545 images are encoded only once
    encoded_img_cache: dict[Path, tuple[bytes, int, int, str, str]] = {}
    by_subset: dict[str, list[dict[str, Any]]] = {"QA": [], "MC": [], "TF": []}

    for subset_tag, json_fname, img_folder in spec_map:
        raw_items = json.loads((local_repo / json_fname).read_text(encoding="utf-8"))
        for idx, item in enumerate(raw_items):
            img_path = _resolve_finchart_image_path(local_repo, img_folder, str(item["image"]))
            if img_path is None:
                continue
            if img_path not in encoded_img_cache:
                with Image.open(img_path) as pil_im:
                    encoded_img_cache[img_path] = resize_and_encode_pil(pil_im)
            png_bytes, w, h, sha256, phash = encoded_img_cache[img_path]

            q_text = str(item["question"]).strip()
            ans_raw = str(item["answer"]).strip()
            num_val: float | None = None

            if subset_tag == "MC":
                choices = item.get("choices") or {}
                if isinstance(choices, dict) and choices:
                    opts = "\n".join(f"({k}) {v}" for k, v in sorted(choices.items()))
                    q_text = f"{q_text}\nChoices:\n{opts}"
                task_type = "mc"
            elif subset_tag == "TF":
                task_type = "tf"
            else:
                num_val = extract_first_number(ans_raw)
                clean_check = (
                    ans_raw.replace(",", "").replace("$", "").replace("%", "").replace(".", "", 1).lstrip("-+")
                )
                task_type = "numeric_qa" if (num_val is not None and clean_check.isdigit()) else "exact_str"

            by_subset[subset_tag].append(
                {
                    "sample_id": f"finchart_{subset_tag.lower()}_{idx:04d}",
                    "split": "eval_finchart",
                    "source": f"finchart_bench_{subset_tag.lower()}",
                    "license": "Academic-Eval-Only",
                    "task_type": task_type,
                    "twin_group_id": "",
                    "twin_variant": "",
                    "image_bytes": png_bytes,
                    "image_width": w,
                    "image_height": h,
                    "image_sha256": sha256,
                    "image_phash": phash,
                    "question": q_text,
                    "answer": ans_raw,
                    "numeric_value": num_val if task_type == "numeric_qa" else None,
                    "gt_boxes_json": "[]",
                    "has_gt_boxes": False,
                    "gold_response": "",
                    "metadata_json": json.dumps(
                        {"subset": subset_tag, "orig_image": str(item["image"])}
                    ),
                }
            )

    all_rows = by_subset["QA"] + by_subset["MC"] + by_subset["TF"]
    if cache_full:
        write_canonical_parquet(
            all_rows,
            bundle_dir / "finchart_full_cache.parquet",
            split_name="eval_finchart_full",
        )

    rng = np.random.default_rng(seed)
    n_qa = min(len(by_subset["QA"]), stratified_n - 2 * (stratified_n // 3))
    n_mc = min(len(by_subset["MC"]), stratified_n // 3)
    n_tf = min(len(by_subset["TF"]), stratified_n - n_qa - n_mc)

    stratified: list[dict[str, Any]] = []
    for subset_tag, take_n in (("QA", n_qa), ("MC", n_mc), ("TF", n_tf)):
        pool = by_subset[subset_tag]
        chosen_idx = sorted(rng.choice(len(pool), size=take_n, replace=False).tolist())
        stratified.extend(pool[i] for i in chosen_idx)

    write_canonical_parquet(stratified, bundle_dir / "eval_finchart.parquet", split_name="eval_finchart")
    return {
        "finchart_unique_images": len(encoded_img_cache),
        "finchart_full_rows": len(all_rows),
        "finchart_stratified_rows": len(stratified),
    }


def stream_refchartqa_test(target_count: int = 200) -> list[dict[str, Any]]:
    """Stream held-out test rows from omoured/RefChartQA test split."""
    from datasets import load_dataset

    ds = load_dataset(
        "omoured/RefChartQA",
        split="test",
        streaming=True,
        cache_dir=str(DEFAULT_HF_CACHE_DIR),
    )
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in ds:
        if len(rows) >= target_count:
            break
        rid = str(raw.get("id", ""))
        if rid in seen:
            continue
        conv = convert_refchartqa_row(
            raw, split_label="eval_grounded_stress", source_label="refchartqa_test"
        )
        if conv is None:
            continue
        seen.add(rid)
        conv["gold_response"] = ""
        rows.append(conv)
    return rows


def load_chartx_multi_axis_finance_test(target_count: int = 100) -> list[dict[str, Any]]:
    """Extract 100 held-out multi-axis & Business/Finance test charts from InternScience/ChartX."""
    from huggingface_hub import hf_hub_download

    ann_path = Path(
        hf_hub_download(
            "InternScience/ChartX",
            "ChartX_annotation_test.json",
            repo_type="dataset",
            cache_dir=str(DEFAULT_HF_CACHE_DIR),
        )
    )
    zip_path = Path(
        hf_hub_download(
            "InternScience/ChartX",
            "ChartX_png.zip",
            repo_type="dataset",
            cache_dir=str(DEFAULT_HF_CACHE_DIR),
        )
    )

    annotations = json.loads(ann_path.read_text(encoding="utf-8"))
    priority_types = {"multi-axes", "candlestick", "bar_chart_num", "line_chart_num", "bar_chart", "line_chart"}
    priority_topics = {"Business and Finance", "Commerce and Retail", "Economics"}

    def _priority_key(entry: dict[str, Any]) -> tuple[int, int]:
        ct = str(entry.get("chart_type", ""))
        tp = str(entry.get("topic", ""))
        score_a = 0 if ct == "multi-axes" else (1 if tp in priority_topics else (2 if ct in priority_types else 3))
        return (score_a, 0 if tp in priority_topics else 1)

    ranked = sorted(annotations, key=_priority_key)
    rows: list[dict[str, Any]] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        zip_names = set(zf.namelist())
        basename_lookup = {Path(n).name: n for n in zip_names if n.lower().endswith(".png")}

        for idx, item in enumerate(ranked):
            if len(rows) >= target_count:
                break
            qa = item.get("QA") or {}
            q_text = str(qa.get("input", "")).strip()
            a_text = str(qa.get("output", "")).strip()
            if not q_text or not a_text:
                continue

            rel_img = str(item.get("img", "")).lstrip("./")
            member = rel_img if rel_img in zip_names else basename_lookup.get(Path(rel_img).name)
            if not member:
                continue

            raw_bytes = zf.read(member)
            with Image.open(io.BytesIO(raw_bytes)) as pil_im:
                png_bytes, w, h, sha256, phash = resize_and_encode_pil(pil_im)

            num_val = extract_first_number(a_text)
            clean_check = (
                a_text.replace(",", "").replace("$", "").replace("%", "").replace(".", "", 1).lstrip("-+")
            )
            task_type = "numeric_qa" if (num_val is not None and clean_check.isdigit()) else "exact_str"

            rows.append(
                {
                    "sample_id": f"chartx_test_{item.get('imgname', idx)}",
                    "split": "eval_grounded_stress",
                    "source": "chartx_test",
                    "license": "Apache-2.0",
                    "task_type": task_type,
                    "twin_group_id": "",
                    "twin_variant": "",
                    "image_bytes": png_bytes,
                    "image_width": w,
                    "image_height": h,
                    "image_sha256": sha256,
                    "image_phash": phash,
                    "question": q_text,
                    "answer": a_text,
                    "numeric_value": num_val if task_type == "numeric_qa" else None,
                    "gt_boxes_json": "[]",
                    "has_gt_boxes": False,
                    "gold_response": "",
                    "metadata_json": json.dumps(
                        {
                            "chart_type": item.get("chart_type"),
                            "topic": item.get("topic"),
                            "title": item.get("title"),
                        }
                    ),
                }
            )
    return rows


def build_and_save_eval_suite(
    bundle_dir: Path = DEFAULT_BUNDLE_DIR,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Build all 3 locked held-out evaluation Parquets."""
    fc_stats = build_finchart_bench_eval(bundle_dir=bundle_dir, stratified_n=500, cache_full=True)

    ref_test = stream_refchartqa_test(target_count=200)
    cx_test = load_chartx_multi_axis_finance_test(target_count=100)
    eval_twins = synthesize_counterfactual_twins(
        num_pairs=100,
        split_mode="eval",
        seed_offset=900_000,
        max_workers=max_workers,
    )
    for r in eval_twins:
        r["gold_response"] = ""

    grounded_stress = ref_test + cx_test + eval_twins
    write_canonical_parquet(
        grounded_stress,
        bundle_dir / "eval_grounded_stress.parquet",
        split_name="eval_grounded_stress",
    )

    table_retention = build_table_replay_slice(
        total_rows=200,
        split_mode="eval",
        apache_strict=False,
    )
    for r in table_retention:
        r["gold_response"] = ""
    write_canonical_parquet(
        table_retention,
        bundle_dir / "eval_table_retention.parquet",
        split_name="eval_table_retention",
    )

    return {
        **fc_stats,
        "eval_grounded_stress_rows": len(grounded_stress),
        "refchartqa_test_rows": len(ref_test),
        "chartx_test_rows": len(cx_test),
        "eval_twin_rows": len(eval_twins),
        "eval_table_retention_rows": len(table_retention),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build locked held-out evaluation Parquets")
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()

    stats = build_and_save_eval_suite(bundle_dir=args.bundle_dir, max_workers=args.max_workers)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
