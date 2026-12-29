"""Unit tests for Matplotlib counterfactual twin synthesis, table synthesis, and pHash zero-leakage."""

from __future__ import annotations

import io
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

from chart_grounding_rl.contract import (
    norm1000_to_pixel_box,
    parse_grounding_json,
    parse_structured_output,
)
from data_pipeline.build_train_mix import write_canonical_parquet
from data_pipeline.synth_matplotlib_twins import synthesize_counterfactual_twins
from data_pipeline.synth_table_replay import build_table_replay_slice
from data_pipeline.verify_zero_leakage import verify_bundle_zero_leakage
from train.rewards import compute_total_reward


def test_counterfactual_twins_pixel_exact_boxes_and_gold_traces() -> None:
    # 3 pairs cover all 3 families: dual_axis_bar_line, stacked_waterfall, footnote_adjusted_bar
    rows = synthesize_counterfactual_twins(num_pairs=3, split_mode="train", max_workers=1)
    assert len(rows) == 6

    for p_idx in range(3):
        row_a = rows[2 * p_idx]
        row_b = rows[2 * p_idx + 1]
        assert row_a["twin_group_id"] == row_b["twin_group_id"]
        assert row_a["twin_variant"] == "A" and row_b["twin_variant"] == "B"
        # Counterfactual invariance contract: identical question, distinct numeric answer
        assert row_a["question"] == row_b["question"]
        assert row_a["answer"] != row_b["answer"]

        for r in (row_a, row_b):
            parsed = parse_structured_output(r["gold_response"])
            assert parsed.is_strict_valid
            boxes, ok_json, ok_ints = parse_grounding_json(r["gt_boxes_json"])
            assert ok_json and ok_ints and len(boxes) >= 2

            # Gold SFT trace must achieve maximum spatial, accuracy, and format rewards
            rew = compute_total_reward(r["gold_response"], r["answer"], boxes, task_type="numeric_qa")
            assert rew["r_spatial"] == 1.0
            assert rew["r_acc"] == 1.0
            assert rew["r_fmt_len"] == 1.0

            # Pixel-level sanity check: grounded box must contain actual rendered ink (not pure background)
            img = Image.open(io.BytesIO(r["image_bytes"])).convert("RGB")
            arr = np.asarray(img, dtype=np.float32)
            w, h = img.size
            for box in boxes:
                px0, py0, px1, py1 = norm1000_to_pixel_box(box, w, h)
                patch = arr[py0:py1, px0:px1]
                assert patch.size > 0
                # Variance > 1.0 confirms non-blank bar border / marker / footnote glyphs inside box
                assert float(patch.std()) > 1.5


def test_financial_table_synthesis_and_leakage_detector(tmp_path: Path) -> None:
    train_twins = synthesize_counterfactual_twins(num_pairs=2, split_mode="train", max_workers=1)
    train_tables = build_table_replay_slice(total_rows=2, split_mode="train", apache_strict=True)
    eval_twins = synthesize_counterfactual_twins(num_pairs=2, split_mode="eval", max_workers=1)
    eval_tables = build_table_replay_slice(total_rows=2, split_mode="eval", apache_strict=True)

    bundle = tmp_path / "bundle"
    write_canonical_parquet(train_twins, bundle / "sft_400.parquet", "sft")
    write_canonical_parquet(train_tables, bundle / "grpo_2000.parquet", "grpo")
    write_canonical_parquet(eval_twins, bundle / "eval_finchart.parquet", "eval_finchart")
    write_canonical_parquet(eval_twins, bundle / "eval_grounded_stress.parquet", "eval_grounded_stress")
    write_canonical_parquet(eval_tables, bundle / "eval_table_retention.parquet", "eval_table_retention")

    clean_report = verify_bundle_zero_leakage(bundle, max_hamming_threshold=10)
    assert clean_report["passed"] is True
    assert len(clean_report["exact_sha256_collisions"]) == 0

    # Inject a re-encoded JPEG copy (different SHA256, near-identical pHash!) into eval to verify pHash catch
    leaked_row = dict(train_twins[0])
    leaked_img = Image.open(io.BytesIO(leaked_row["image_bytes"])).convert("RGB")
    jpeg_buf = io.BytesIO()
    leaked_img.save(jpeg_buf, format="JPEG", quality=92)
    leaked_bytes = jpeg_buf.getvalue()
    leaked_row["sample_id"] = "injected_leak"
    leaked_row["image_bytes"] = leaked_bytes
    leaked_row["image_sha256"] = "different_sha_via_jpeg_recompression"
    leaked_row["image_phash"] = str(imagehash.phash(Image.open(io.BytesIO(leaked_bytes)), hash_size=16))

    write_canonical_parquet(eval_tables + [leaked_row], bundle / "eval_table_retention.parquet", "eval_table_retention")
    leak_report = verify_bundle_zero_leakage(bundle, max_hamming_threshold=10)
    assert leak_report["passed"] is False
    assert len(leak_report["phash_near_duplicate_collisions"]) >= 1
