#!/usr/bin/env bash
# 1-Command Cloud RunPod Bootstrap for Waves 2-4 (L40S 48GB / RTX A6000 48GB)
# Usage:
#   bash scripts/runpod_bootstrap.sh [--hf-bundle <user>/chart-grounding-bundle] [--tarball data_bundle.tar.gz]
set -euo pipefail

HF_BUNDLE_REPO=""
TARBALL_PATH="data_bundle.tar.gz"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hf-bundle)
      HF_BUNDLE_REPO="$2"
      shift 2
      ;;
    --tarball)
      TARBALL_PATH="$2"
      shift 2
      ;;
    *)
      echo "Unknown flag: $1"
      exit 1
      ;;
  esac
done

echo "=== [1/4] Verifying Cloud GPU & bf16 Capability ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "=== [2/4] Installing uv & GPU Training Environment ==="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv sync --extra gpu --extra ui
# Install Unsloth cleanly on GPU host only (Qwen3.5-4B hybrid DeltaNet bf16 support)
uv pip install --upgrade "unsloth>=2025.3" "unsloth_zoo>=2025.3"

echo "=== [3/4] Acquiring Pre-Validated Parquet Data Bundle ==="
mkdir -p data/bundle
if [[ -n "$HF_BUNDLE_REPO" ]]; then
  echo "Pulling private HF dataset bundle from $HF_BUNDLE_REPO ..."
  uv run python -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='${HF_BUNDLE_REPO}', repo_type='dataset', local_dir='data/bundle')
"
elif [[ -f "$TARBALL_PATH" ]]; then
  echo "Extracting $TARBALL_PATH ..."
  tar -xzf "$TARBALL_PATH"
fi

echo "=== [4/4] Verifying Bundle Manifest Checksums ==="
if [[ -f "data/bundle/manifest.json" ]]; then
  uv run python -m data_pipeline.export_bundle --verify-only --bundle-dir data/bundle
  echo "RunPod environment and Parquet bundle verified. Ready for Wave 2 baselines!"
else
  echo "Warning: data/bundle/manifest.json not found yet. Upload data_bundle.tar.gz or pass --hf-bundle."
fi
