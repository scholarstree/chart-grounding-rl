"""Global constants, CPU isolation guard, and canonical system prompts."""

from __future__ import annotations

import os
from pathlib import Path


def enforce_cpu_only() -> None:
    """Force zero local GPU visibility for Waves 0 & 1 CPU execution."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BUNDLE_DIR = REPO_ROOT / "data" / "bundle"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_HF_CACHE_DIR = Path(
    os.environ.get(
        "CHART_RL_HF_CACHE",
        os.environ.get("HF_HOME", str(Path.home() / ".cache" / "hf_chart_grounding_rl")),
    )
)

COORD_MIN = 0
COORD_MAX = 1000
MAX_IMAGE_SIDE_PX = 768

THINK_IDEAL_MAX_TOKENS = 120
THINK_PENALTY_MAX_TOKENS = 220

TWSG_SYSTEM_PROMPT = (
    "You are a precise visual chart and financial table analyst. "
    "Inspect the image carefully and respond in a single pass using exact XML tags:\n"
    "1. <grounding>[{\"label\": \"element description\", \"box\": [x0, y0, x1, y1]}]</grounding> "
    "containing integer bounding boxes normalized to [0, 1000] (top-left origin) for every "
    "bar, marker, axis label, footnote, or table cell required to answer the question.\n"
    "2. <think>Concise step-by-step reading of the grounded values and arithmetic (under 100 words).</think>\n"
    "3. <answer>Final concise answer only (numeric value without extra prose, option letter, or True/False).</answer>"
)

VERBAL_CONFIDENCE_ADDENDUM = (
    "\nAfter </answer>, also output <confidence>p</confidence> where p is a decimal in [0.00, 1.00] "
    "estimating the probability that your answer is exact."
)

PARQUET_COLUMNS = [
    "sample_id",
    "split",
    "source",
    "license",
    "task_type",
    "twin_group_id",
    "twin_variant",
    "image_bytes",
    "image_width",
    "image_height",
    "image_sha256",
    "image_phash",
    "question",
    "answer",
    "numeric_value",
    "gt_boxes_json",
    "has_gt_boxes",
    "gold_response",
    "metadata_json",
]
