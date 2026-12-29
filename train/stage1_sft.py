"""Wave 3 (Stage 1 / Row 3): Cold-Start Structured Grounding SFT on 400 deterministic traces.

CRITICAL GPU RULE (Qwen3.5-4B hybrid Gated DeltaNet / Attention):
  Must load via FastVisionModel.from_pretrained(..., load_in_4bit=False, load_in_16bit=True, fast_inference=False)
  with bf16 LoRA across vision + language attention & MLP modules.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image

from chart_grounding_rl.constants import DEFAULT_BUNDLE_DIR, TWSG_SYSTEM_PROMPT


def load_sft_conversations(sft_parquet_path: Path) -> list[dict[str, Any]]:
    """Convert sft_400.parquet rows into Unsloth multimodal chat format."""
    table = pq.read_table(sft_parquet_path)
    rows = table.to_pylist()
    dataset: list[dict[str, Any]] = []
    for row in rows:
        img = Image.open(io.BytesIO(row["image_bytes"])).convert("RGB")
        dataset.append(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {
                                "type": "text",
                                "text": f"{TWSG_SYSTEM_PROMPT}\n\nQuestion: {row['question']}",
                            },
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": row["gold_response"]},
                        ],
                    },
                ]
            }
        )
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Cold-Start Structured Grounding SFT (400 rows)")
    parser.add_argument("--model-name", default="unsloth/Qwen3.5-4B")
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/stage1_sft"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--push-to-hf", default=None, help="Optional HF repo ID for immediate checkpoint push")
    args = parser.parse_args()

    from unsloth import FastVisionModel  # noqa: I001
    from unsloth.trainer import UnslothVisionDataCollator
    from trl import SFTConfig, SFTTrainer

    sft_parquet = args.bundle_dir / "sft_400.parquet"
    if not sft_parquet.exists():
        raise FileNotFoundError(f"Missing SFT parquet shard: {sft_parquet}")

    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=args.model_name,
        load_in_4bit=False,
        load_in_16bit=True,
        fast_inference=False,
    )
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
        use_rslora=False,
    )
    FastVisionModel.for_training(model)

    # Override Qwen3.5's default Jinja template, which strips text before <think> in assistant turns.
    # This preserves <grounding>...</grounding>\n<think>...</think>\n<answer>...</answer> verbatim
    # while matching Qwen3.5's native enable_thinking=False assistant prefix.
    twsg_chat_template = (
        "{% for message in messages %}"
        "<|im_start|>{{ message['role'] }}\n"
        "{% if message['role'] == 'assistant' %}<think>\n\n</think>\n\n{% endif %}"
        "{% if message['content'] is string %}{{ message['content'] }}"
        "{% else %}{% for item in message['content'] %}"
        "{% if item['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
        "{% elif item['type'] == 'text' %}{{ item['text'] }}{% endif %}"
        "{% endfor %}{% endif %}"
        "<|im_end|>\n"
        "{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n\n</think>\n\n{% endif %}"
    )
    tokenizer.chat_template = twsg_chat_template
    if hasattr(tokenizer, "tokenizer"):
        tokenizer.tokenizer.chat_template = twsg_chat_template

    train_conversations = load_sft_conversations(sft_parquet)

    training_args = SFTConfig(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        warmup_ratio=0.08,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        bf16=True,
        fp16=False,
        logging_steps=5,
        optim="adamw_torch_fused",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=args.seed,
        save_strategy="epoch",
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=1536,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=train_conversations,
        args=training_args,
    )
    trainer.train()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Saved Stage-1 Cold-Start SFT adapter to {args.output_dir}")

    if args.push_to_hf:
        from hub.push_artifacts import push_checkpoint_to_hf

        push_checkpoint_to_hf(args.output_dir, repo_id=args.push_to_hf, subfolder="stage1_sft")


if __name__ == "__main__":
    main()
