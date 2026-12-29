"""Portable Cloud Bundle Exporter & Manifest Verifier (data/bundle/*.parquet + manifest.json).

Supports:
  1. --build-all                        : Build train mix + eval suite + pHash zero-leakage check + 10 previews + manifest.json
  2. --verify-only                      : Verify SHA256 checksums & row counts against manifest.json (used on RunPod)
  3. --push-private-hf <user>/<dataset> : Upload bundle to a private Hugging Face Dataset repo (500+ MB/s RunPod pull)
  4. --export-tarball data_bundle.tar.gz: Compress data/bundle/ for direct scp / rsync transfer
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import time
from pathlib import Path
from typing import Any

from chart_grounding_rl.constants import DEFAULT_BUNDLE_DIR, enforce_cpu_only

enforce_cpu_only()

import pyarrow.parquet as pq

from data_pipeline.build_eval_suite import build_and_save_eval_suite
from data_pipeline.build_train_mix import build_and_save_train_mix
from data_pipeline.render_sample_preview import generate_sample_previews
from data_pipeline.verify_zero_leakage import verify_bundle_zero_leakage

CORE_BUNDLE_FILES = (
    "sft_400.parquet",
    "grpo_2000.parquet",
    "eval_finchart.parquet",
    "eval_grounded_stress.parquet",
    "eval_table_retention.parquet",
)

OPTIONAL_BUNDLE_FILES = ("finchart_full_cache.parquet",)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_bundle_manifest(
    bundle_dir: Path = DEFAULT_BUNDLE_DIR,
    leakage_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute SHA256 checksums, byte sizes, and row counts for all bundle Parquet files."""
    files_meta: dict[str, Any] = {}
    total_bytes = 0

    for fname in CORE_BUNDLE_FILES + OPTIONAL_BUNDLE_FILES:
        fpath = bundle_dir / fname
        if not fpath.exists():
            if fname in CORE_BUNDLE_FILES:
                raise FileNotFoundError(f"Missing required bundle shard: {fpath}")
            continue
        size_b = fpath.stat().st_size
        total_bytes += size_b
        meta = pq.read_metadata(fpath)
        files_meta[fname] = {
            "num_rows": meta.num_rows,
            "size_bytes": size_b,
            "size_mb": round(size_b / (1024.0 * 1024.0), 2),
            "sha256": _file_sha256(fpath),
        }

    if leakage_report is None:
        leakage_report = verify_bundle_zero_leakage(bundle_dir)
    if not leakage_report["passed"]:
        raise RuntimeError(f"Zero-leakage audit failed: {json.dumps(leakage_report, indent=2)}")

    manifest = {
        "bundle_version": "1.0.0",
        "coordinate_contract": "[0, 1000]^4 integer [x0, y0, x1, y1] top-left origin",
        "max_image_side_px": 768,
        "created_at_unix": int(time.time()),
        "total_size_mb": round(total_bytes / (1024.0 * 1024.0), 2),
        "zero_leakage_audit": leakage_report,
        "files": files_meta,
    }
    manifest_path = bundle_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_bundle_manifest(bundle_dir: Path = DEFAULT_BUNDLE_DIR) -> bool:
    """Verify every Parquet file in bundle_dir matches manifest.json SHA256 and row counts."""
    manifest_path = bundle_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for fname, expected in manifest["files"].items():
        fpath = bundle_dir / fname
        if fname in OPTIONAL_BUNDLE_FILES and not fpath.exists():
            continue
        if not fpath.exists():
            raise FileNotFoundError(f"Missing bundle file listed in manifest: {fpath}")
        actual_sha = _file_sha256(fpath)
        if actual_sha != expected["sha256"]:
            raise ValueError(f"SHA256 mismatch for {fname}: expected {expected['sha256']}, got {actual_sha}")
        actual_rows = pq.read_metadata(fpath).num_rows
        if actual_rows != expected["num_rows"]:
            raise ValueError(f"Row count mismatch for {fname}: expected {expected['num_rows']}, got {actual_rows}")
    return True


def export_tarball(bundle_dir: Path, tarball_path: Path, include_full_cache: bool = False) -> Path:
    """Pack portable data/bundle/ into a compact .tar.gz for RunPod scp/rsync."""
    with tarfile.open(tarball_path, "w:gz") as tar:
        for fname in CORE_BUNDLE_FILES:
            tar.add(bundle_dir / fname, arcname=f"data/bundle/{fname}")
        if include_full_cache and (bundle_dir / "finchart_full_cache.parquet").exists():
            tar.add(
                bundle_dir / "finchart_full_cache.parquet",
                arcname="data/bundle/finchart_full_cache.parquet",
            )
        tar.add(bundle_dir / "manifest.json", arcname="data/bundle/manifest.json")
    return tarball_path


def push_bundle_to_private_hf(bundle_dir: Path, repo_id: str) -> None:
    """Push data/bundle/*.parquet + manifest.json to a private Hugging Face Dataset repository."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    for fname in CORE_BUNDLE_FILES + ("manifest.json",):
        fpath = bundle_dir / fname
        api.upload_file(
            path_or_fileobj=str(fpath),
            path_in_repo=fname,
            repo_id=repo_id,
            repo_type="dataset",
        )
    print(f"Uploaded private dataset bundle -> hf://datasets/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build, verify, and export portable Cloud GPU Parquet bundle")
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--build-all", action="store_true")
    parser.add_argument("--apache-strict", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--export-tarball", type=Path, default=None)
    parser.add_argument("--push-private-hf", default=None)
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()

    if args.verify_only:
        verify_bundle_manifest(args.bundle_dir)
        print(f"Verified all Parquet shards in {args.bundle_dir} against manifest.json.")
        return

    if args.build_all:
        print("=== [1/4] Building 2,400-Row SFT + Vision-GRPO Training Mix (CPU) ===")
        train_stats = build_and_save_train_mix(
            bundle_dir=args.bundle_dir,
            apache_strict=args.apache_strict,
            max_workers=args.max_workers,
        )
        print(json.dumps(train_stats, indent=2))

        print("=== [2/4] Building Locked Held-Out Evaluation Suite (CPU) ===")
        eval_stats = build_and_save_eval_suite(
            bundle_dir=args.bundle_dir,
            max_workers=args.max_workers,
        )
        print(json.dumps(eval_stats, indent=2))

        print("=== [3/4] Running pHash & SHA256 Zero-Leakage Verification ===")
        leakage = verify_bundle_zero_leakage(args.bundle_dir)
        manifest = write_bundle_manifest(args.bundle_dir, leakage_report=leakage)
        print(f"Zero-leakage passed={leakage['passed']} (min pHash Hamming={leakage['min_observed_hamming_distance']})")
        print(f"Total portable bundle size: {manifest['total_size_mb']} MB")

        print("=== [4/4] Rendering 10 Bounding-Box Sample Previews ===")
        previews = generate_sample_previews(args.bundle_dir, num_previews=10)
        print(f"Generated {len(previews)} red-bbox inspection PNGs in {args.bundle_dir / 'sample_preview'}")

    if not (args.bundle_dir / "manifest.json").exists():
        write_bundle_manifest(args.bundle_dir)

    if args.export_tarball:
        out_tar = export_tarball(args.bundle_dir, args.export_tarball)
        print(f"Exported tarball -> {out_tar}")

    if args.push_private_hf:
        push_bundle_to_private_hf(args.bundle_dir, args.push_private_hf)


if __name__ == "__main__":
    main()
