"""Wave 3 (Stage 2 / Rows 4 & 5): Perceptual Vision-GRPO with 15% Visual-Table Replay.

Supports:
  --ablation full-twsg     (Row 5: R_spatial + R_acc + R_fmt_len across 2,000 rows incl. 15% table replay)
  --ablation answer-only   (Row 4: R_spatial = 0 control proving G-A+ shortcut inflation without IoU reward)
  --gpu-profile 48gb       (Default for RunPod L40S / RTX A6000 48GB: 768x768, G=6, batch=2, accum=4)
  --gpu-profile 24gb       (Fallback for 24GB GPUs: 512x512, G=4, batch=1, accum=8)

CRITICAL GPU RULE (Qwen3.5-4B hybrid Gated DeltaNet / Attention):
  load_in_4bit=False, load_in_16bit=True (bf16), fast_inference=False
"""

from __future__ import annotations

import argparse
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image

from chart_grounding_rl.constants import DEFAULT_BUNDLE_DIR, TWSG_SYSTEM_PROMPT
from train.rewards import (
    trl_accuracy_reward_func,
    trl_format_length_reward_func,
    trl_spatial_reward_func,
)


@dataclass(frozen=True)
class GPUProfileConfig:
    name: str
    max_side_px: int
    max_pixels: int
    num_generations: int
    per_device_train_batch_size: int
    gradient_accumulation_steps: int


GPU_PROFILES: dict[str, GPUProfileConfig] = {
    "48gb": GPUProfileConfig(
        name="48gb",
        max_side_px=768,
        max_pixels=768 * 768,
        num_generations=4,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
    ),
    "24gb": GPUProfileConfig(
        name="24gb",
        max_side_px=512,
        max_pixels=512 * 512,
        num_generations=4,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
    ),
}


def load_grpo_dataset(grpo_parquet_path: Path, max_side_px: int) -> Any:
    """Load grpo_2000.parquet into a Hugging Face Dataset ready for TRL GRPOTrainer."""
    from datasets import Dataset

    table = pq.read_table(grpo_parquet_path)
    rows = table.to_pylist()
    records: list[dict[str, Any]] = []
    for row in rows:
        img = Image.open(io.BytesIO(row["image_bytes"])).convert("RGB")
        w, h = img.size
        if max(w, h) > max_side_px:
            scale = max_side_px / float(max(w, h))
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        records.append(
            {
                "prompt": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {
                                "type": "text",
                                "text": f"{TWSG_SYSTEM_PROMPT}\n\nQuestion: {row['question']}",
                            },
                        ],
                    }
                ],
                "image": img,
                "answer": row["answer"],
                "task_type": row["task_type"],
                "gt_boxes_json": row["gt_boxes_json"],
                "source": row["source"],
            }
        )
    return Dataset.from_list(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Perceptual Vision-GRPO Trainer")
    parser.add_argument("--sft-adapter", default="checkpoints/stage1_sft", help="Stage-1 SFT checkpoint or base model")
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--gpu-profile", choices=["48gb", "24gb"], default="48gb")
    parser.add_argument("--ablation", choices=["full-twsg", "answer-only"], default="full-twsg")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--push-results-to-hf", default=None, help="Auto-push adapter to HF Repo ID")
    args = parser.parse_args()

    from unsloth import FastVisionModel  # noqa: I001
    from trl import GRPOConfig, GRPOTrainer

    profile = GPU_PROFILES[args.gpu_profile]
    # Match step budgets across Row 4 (answer-only) and Row 5 (full-twsg) for clean ablation
    default_steps = 200
    max_steps = args.max_steps if args.max_steps is not None else default_steps
    output_dir = args.output_dir or Path(
        "checkpoints/stage2_ans_only_grpo"
        if args.ablation == "answer-only"
        else "checkpoints/stage2_twsg_grpo"
    )

    grpo_parquet = args.bundle_dir / "grpo_2000.parquet"
    if not grpo_parquet.exists():
        raise FileNotFoundError(f"Missing GRPO parquet shard: {grpo_parquet}")

    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=str(args.sft_adapter),
        load_in_4bit=False,
        load_in_16bit=True,
        fast_inference=False,
    )
    if not hasattr(model, "peft_config"):
        model = FastVisionModel.get_peft_model(
            model,
            finetune_vision_layers=True,
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=True,
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            random_state=args.seed,
        )
    FastVisionModel.for_training(model)

    dataset = load_grpo_dataset(grpo_parquet, max_side_px=profile.max_side_px)

    if args.ablation == "answer-only":
        reward_funcs = [trl_accuracy_reward_func, trl_format_length_reward_func]
        reward_weights = [1.0, 0.25]
    else:
        reward_funcs = [
            trl_spatial_reward_func,
            trl_accuracy_reward_func,
            trl_format_length_reward_func,
        ]
        # Balanced spatial weight (0.40) avoids cannibalizing table retention & FinChart accuracy
        reward_weights = [0.40, 1.00, 0.25]

    grpo_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "learning_rate": args.lr,
        "bf16": True,
        "fp16": False,
        "per_device_train_batch_size": profile.per_device_train_batch_size,
        "gradient_accumulation_steps": profile.gradient_accumulation_steps,
        "num_generations": profile.num_generations,
        "max_prompt_length": 1536,
        "max_completion_length": 512,
        "max_steps": max_steps,
        "save_steps": 50,
        "logging_steps": 5,
        "optim": "adamw_torch_fused",
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.05,
        "beta": 0.04,
        "reward_weights": reward_weights,
        "seed": args.seed,
        "report_to": "none",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        grpo_config = GRPOConfig(**grpo_kwargs)
    except TypeError:
        grpo_kwargs.pop("chat_template_kwargs", None)
        grpo_config = GRPOConfig(**grpo_kwargs)

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_funcs,
        args=grpo_config,
        train_dataset=dataset,
    )
    trainer.train()

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Saved Stage-2 ({args.ablation}) checkpoint to {output_dir}")

    if args.push_results_to_hf:
        from hub.push_artifacts import push_checkpoint_to_hf

        push_checkpoint_to_hf(
            output_dir,
            repo_id=args.push_results_to_hf,
            subfolder=output_dir.name,
        )


if __name__ == "__main__":
    main()
