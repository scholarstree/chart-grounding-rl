"""Auto-sync checkpoints, evaluation JSONs, and strictly-traced MODEL_CARD.md to Hugging Face Hub.

Ensures zero data loss when terminating a cloud GPU instance after evaluation,
and enforces that every reported metric traces directly to results/*.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from chart_grounding_rl.constants import DEFAULT_RESULTS_DIR

ROW_SPECS = [
    ("row1_molmo3_zeroshot.json", "allenai/Molmo3-4B (Zero-Shot, N=560 gate)"),
    ("v2_row2_qwen35_zeroshot_full1200.json", "unsloth/Qwen3.5-4B (Zero-Shot + Verbal Self-Probing)"),
    ("v2_row3_qwen35_stage1_sft.json", "Qwen3.5-4B + Stage-1 Cold-Start SFT (400 rows)"),
    ("v2_row4_qwen35_answer_only_grpo.json", "Qwen3.5-4B + Answer-Only Vision-GRPO (Control)"),
    ("v2_row5_qwen35_twsg_grpo.json", "Qwen3.5-4B-TwSG-GRPO (Full Perceptual RL + 15% Replay)"),
    ("v3_row6_qwen35_twsg_grpo_label_aware_mask.json", "Qwen3.5-4B-TwSG-GRPO + Label-Aware Pixel-Mask Deferral"),
]


def _fmt_metric(val: Any) -> str:
    if isinstance(val, float):
        return f"{val * 100.0:.2f}%"
    return "pending"


def render_model_card_from_results(results_dir: Path = DEFAULT_RESULTS_DIR) -> str:
    """Build MODEL_CARD.md populated strictly from actual JSON evaluation outputs in results/."""
    lines = [
        "---",
        "license: apache-2.0",
        "base_model: unsloth/Qwen3.5-4B",
        "tags:",
        "  - vision-language",
        "  - chart-understanding",
        "  - grpo",
        "  - visual-grounding",
        "  - confidence-calibration",
        "---",
        "",
        "# Qwen3.5-4B-TwSG-GRPO: Single-Pass Structured Chart Grounding & Counterfactual Calibration",
        "",
        "Fine-tuned `Qwen3.5-4B` adapter emitting single-pass `<grounding>`, `<think>`, and `<answer>` XML tags with `[0, 1000]^4` bounding boxes, trained via Cold-Start SFT followed by Perceptual Vision-GRPO (`IoU + CenterInBox + NumericAcc + LengthClip`) with 15% visual-table OCR replay.",
        "",
        "## Traceable Evaluation Table (`results/*.json`)",
        "",
        "| Method | FinChart-Bench Acc | Paired-Twin Acc+ | ViEBench G+A+ | ViEBench G-A+ | Table Retention | ConfErr | Source JSON |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for fname, label in ROW_SPECS:
        fpath = results_dir / fname
        if fpath.exists():
            payload = json.loads(fpath.read_text())
            hm = payload.get("headline_metrics", {})
            lines.append(
                f"| {label} | {_fmt_metric(hm.get('finchart_acc'))} | "
                f"{_fmt_metric(hm.get('paired_twin_acc_plus'))} | "
                f"{_fmt_metric(hm.get('grounded_G_plus_A_plus'))} | "
                f"{_fmt_metric(hm.get('grounded_G_minus_A_plus'))} | "
                f"{_fmt_metric(hm.get('table_retention_acc'))} | "
                f"{_fmt_metric(hm.get('conf_err'))} | `results/{fname}` |"
            )
        else:
            lines.append(
                f"| {label} | pending | pending | pending | pending | pending | pending | `results/{fname}` |"
            )
    lines.append("")
    return "\n".join(lines)


def push_checkpoint_to_hf(
    local_dir: Path,
    repo_id: str,
    subfolder: str | None = None,
    private: bool = True,
) -> None:
    """Upload adapter directory to Hugging Face Model Hub."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type="model",
        path_in_repo=subfolder,
    )
    print(f"Uploaded {local_dir} -> hf://{repo_id}/{subfolder or ''}")


def push_results_to_hf(
    results_dir: Path,
    repo_id: str,
    private: bool = True,
) -> None:
    """Generate MODEL_CARD.md from results/*.json and upload results + card to HF Hub."""
    from huggingface_hub import HfApi

    results_dir.mkdir(parents=True, exist_ok=True)
    card_md = render_model_card_from_results(results_dir)
    card_path = results_dir.parent / "MODEL_CARD.md"
    card_path.write_text(card_md, encoding="utf-8")

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(card_path),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
    )
    api.upload_folder(
        folder_path=str(results_dir),
        path_in_repo="results",
        repo_id=repo_id,
        repo_type="model",
    )
    print(f"Synced MODEL_CARD.md and {results_dir} -> hf://{repo_id}/results")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MODEL_CARD.md and push artifacts to HF Hub")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--write-card-only", action="store_true")
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--public", action="store_true")
    args = parser.parse_args()

    card_md = render_model_card_from_results(args.results_dir)
    card_path = args.results_dir.parent / "MODEL_CARD.md"
    card_path.write_text(card_md, encoding="utf-8")
    print(f"Wrote {card_path}")

    if not args.write_card_only and args.repo_id:
        push_results_to_hf(args.results_dir, repo_id=args.repo_id, private=not args.public)
        if args.checkpoint_dir and args.checkpoint_dir.exists():
            push_checkpoint_to_hf(
                args.checkpoint_dir,
                repo_id=args.repo_id,
                subfolder=args.checkpoint_dir.name,
                private=not args.public,
            )


if __name__ == "__main__":
    main()
