"""Zero-Leakage Perceptual Hash (pHash) & SHA256 Audit between Train and Held-Out Eval Splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from chart_grounding_rl.constants import DEFAULT_BUNDLE_DIR, enforce_cpu_only

enforce_cpu_only()

import numpy as np
import pyarrow.parquet as pq

TRAIN_FILES = ("sft_400.parquet", "grpo_2000.parquet")
EVAL_FILES = (
    "eval_finchart.parquet",
    "eval_grounded_stress.parquet",
    "eval_table_retention.parquet",
)


def _hex_phash_to_bytes(hex_str: str) -> np.ndarray:
    raw = bytes.fromhex(hex_str)
    return np.frombuffer(raw, dtype=np.uint8)


def verify_bundle_zero_leakage(
    bundle_dir: Path = DEFAULT_BUNDLE_DIR,
    max_hamming_threshold: int = 10,
) -> dict[str, Any]:
    """Verify zero SHA256 and zero near-duplicate 256-bit pHash overlap between train and eval Parquets."""
    train_records: list[dict[str, str]] = []
    for fname in TRAIN_FILES:
        fpath = bundle_dir / fname
        if fpath.exists():
            tbl = pq.read_table(fpath, columns=["sample_id", "source", "image_sha256", "image_phash"])
            train_records.extend(tbl.to_pylist())

    eval_records: list[dict[str, str]] = []
    for fname in EVAL_FILES:
        fpath = bundle_dir / fname
        if fpath.exists():
            tbl = pq.read_table(fpath, columns=["sample_id", "source", "image_sha256", "image_phash"])
            eval_records.extend(tbl.to_pylist())

    if not train_records or not eval_records:
        raise ValueError(
            f"Cannot verify leakage on empty splits (train={len(train_records)}, eval={len(eval_records)})"
        )

    train_shas = {r["image_sha256"]: r["sample_id"] for r in train_records}
    exact_sha_collisions: list[dict[str, str]] = []
    for er in eval_records:
        if er["image_sha256"] in train_shas:
            exact_sha_collisions.append(
                {
                    "train_sample_id": train_shas[er["image_sha256"]],
                    "eval_sample_id": er["sample_id"],
                    "sha256": er["image_sha256"],
                }
            )

    train_phashes = np.vstack([_hex_phash_to_bytes(r["image_phash"]) for r in train_records])
    eval_phashes = np.vstack([_hex_phash_to_bytes(r["image_phash"]) for r in eval_records])

    xor_bytes = np.bitwise_xor(train_phashes[:, None, :], eval_phashes[None, :, :])
    popcount_lut = np.array([(i).bit_count() for i in range(256)], dtype=np.uint16)
    hamming_mat = popcount_lut[xor_bytes].sum(axis=-1)

    min_hamming = int(hamming_mat.min())
    near_dups_idx = np.argwhere(hamming_mat <= max_hamming_threshold)
    phash_collisions: list[dict[str, Any]] = []
    for ti, ei in near_dups_idx[:25]:
        phash_collisions.append(
            {
                "train_sample_id": train_records[int(ti)]["sample_id"],
                "train_source": train_records[int(ti)]["source"],
                "eval_sample_id": eval_records[int(ei)]["sample_id"],
                "eval_source": eval_records[int(ei)]["source"],
                "hamming_distance": int(hamming_mat[int(ti), int(ei)]),
            }
        )

    passed = (len(exact_sha_collisions) == 0) and (len(phash_collisions) == 0)
    report = {
        "passed": passed,
        "n_train_images": len(train_records),
        "n_eval_images": len(eval_records),
        "max_hamming_threshold": max_hamming_threshold,
        "min_observed_hamming_distance": min_hamming,
        "exact_sha256_collisions": exact_sha_collisions,
        "phash_near_duplicate_collisions": phash_collisions,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify zero SHA256 and pHash overlap between train & eval")
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--max-hamming", type=int, default=10)
    args = parser.parse_args()

    report = verify_bundle_zero_leakage(args.bundle_dir, max_hamming_threshold=args.max_hamming)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit("FATAL: Train/Eval image leakage detected!")


if __name__ == "__main__":
    main()
