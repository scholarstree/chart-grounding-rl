"""Wave 2 (Row 2): Zero-shot evaluation of unsloth/Qwen3.5-4B with verbal self-probing.

Enforces Hard Rule 3 on GPU:
  load_in_4bit=False, load_in_16bit=True (bf16), fast_inference=False
so hybrid Gated DeltaNet / Attention kernels execute via Unsloth's native path cleanly.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image

from chart_grounding_rl.constants import (
    DEFAULT_BUNDLE_DIR,
    DEFAULT_RESULTS_DIR,
    TWSG_SYSTEM_PROMPT,
    VERBAL_CONFIDENCE_ADDENDUM,
)


class UnslothQwen35Predictor:
    """bf16 native-inference predictor for unsloth/Qwen3.5-4B (or fine-tuned LoRA checkpoint)."""

    def __init__(
        self,
        model_path: str = "unsloth/Qwen3.5-4B",
        verbal_probe: bool = True,
        compute_logprobs: bool = False,
    ) -> None:
        from unsloth import FastVisionModel

        self.model_path = model_path
        self.verbal_probe = verbal_probe
        self.compute_logprobs = compute_logprobs
        self.model, self.tokenizer = FastVisionModel.from_pretrained(
            model_name=model_path,
            load_in_4bit=False,
            load_in_16bit=True,
            fast_inference=False,
        )
        FastVisionModel.for_inference(self.model)
        if hasattr(self.tokenizer, "tokenizer"):
            self.tokenizer.tokenizer.padding_side = "left"
        if hasattr(self.tokenizer, "padding_side"):
            self.tokenizer.padding_side = "left"

    def _build_prompt(self, question: str) -> str:
        sys_prompt = TWSG_SYSTEM_PROMPT + (VERBAL_CONFIDENCE_ADDENDUM if self.verbal_probe else "")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": f"{sys_prompt}\n\nQuestion: {question}"},
                ],
            }
        ]
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)

    def _extract_answer_mean_logprob(
        self,
        gen_ids: Any,
        scores: Any,
        sample_idx: int,
        pad_id: int | None,
        eos_id: int | None,
    ) -> float | None:
        """Compute mean token log-probability strictly over the <answer>...</answer> span.

        Falls back to full-sequence mean logprob only when <answer> tags are absent.
        """
        import torch

        if not scores:
            return None

        tok_ids: list[int] = []
        tok_lps: list[float] = []
        for step_idx, logits in enumerate(scores):
            if step_idx >= len(gen_ids):
                break
            tid = int(gen_ids[step_idx].item())
            if pad_id is not None and tid == pad_id:
                break
            log_p = torch.log_softmax(logits[sample_idx].float(), dim=-1)
            tok_ids.append(tid)
            tok_lps.append(float(log_p[tid].item()))
            if eos_id is not None and tid == eos_id:
                break

        if not tok_lps:
            return None

        # Locate exact token indices inside <answer>...</answer> via incremental decoding
        ans_lps: list[float] = []
        running = ""
        in_ans = False
        for tid, lp in zip(tok_ids, tok_lps):
            piece = self.tokenizer.decode([tid], skip_special_tokens=True)
            prev_len = len(running)
            running += piece
            if not in_ans:
                if "<answer>" in running:
                    in_ans = True
                    # Include only if this token goes past the closing '>' of <answer>
                    tag_end = running.find("<answer>") + len("<answer>")
                    if len(running) > tag_end:
                        ans_lps.append(lp)
            else:
                if "</answer>" in running:
                    tag_start = running.find("</answer>")
                    if prev_len < tag_start:
                        ans_lps.append(lp)
                    break
                ans_lps.append(lp)

        target = ans_lps if ans_lps else tok_lps
        return sum(target) / len(target)

    def predict_batch(self, items: list[tuple[bytes, str]]) -> list[dict[str, Any]]:
        """Left-padded batched generation on GPU (~5-7x faster than batch_size=1), with optional answer-token logprobs."""
        import torch

        if len(items) == 1:
            return [self.predict(img_b, q) for img_b, q in items]

        images = [Image.open(io.BytesIO(img_b)).convert("RGB") for img_b, _ in items]
        texts = [self._build_prompt(q) for _, q in items]
        inputs = self.tokenizer(
            images,
            texts,
            add_special_tokens=False,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        prompt_len = inputs["input_ids"].shape[1]
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None and hasattr(self.tokenizer, "tokenizer"):
            pad_id = getattr(self.tokenizer.tokenizer, "pad_token_id", None)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if eos_id is None and hasattr(self.tokenizer, "tokenizer"):
            eos_id = getattr(self.tokenizer.tokenizer, "eos_token_id", None)

        with torch.inference_mode():
            if self.compute_logprobs:
                gen_out = self.model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=False,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
                gen_seq = gen_out.sequences
                scores = gen_out.scores or ()
            else:
                gen_seq = self.model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=False,
                )
                scores = ()

        outputs: list[dict[str, Any]] = []
        for idx in range(len(items)):
            gen_ids = gen_seq[idx, prompt_len:]
            raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            mean_lp = self._extract_answer_mean_logprob(gen_ids, scores, idx, pad_id, eos_id)
            outputs.append({"raw_text": raw_text, "answer_logprob": mean_lp})
        return outputs

    def predict(self, image_bytes: bytes, question: str) -> dict[str, Any]:
        import torch

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        sys_prompt = TWSG_SYSTEM_PROMPT + (VERBAL_CONFIDENCE_ADDENDUM if self.verbal_probe else "")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": f"{sys_prompt}\n\nQuestion: {question}"},
                ],
            }
        ]
        try:
            input_text = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            input_text = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.tokenizer(
            image,
            input_text,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(self.model.device)

        with torch.inference_mode():
            if self.compute_logprobs:
                gen_out = self.model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=False,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
                prompt_len = inputs["input_ids"].shape[1]
                gen_ids = gen_out.sequences[0, prompt_len:]
                raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                mean_logprob: float | None = None
                if gen_out.scores:
                    step_logprobs: list[float] = []
                    for step_idx, logits in enumerate(gen_out.scores):
                        if step_idx >= len(gen_ids):
                            break
                        log_p = torch.log_softmax(logits[0].float(), dim=-1)
                        tok_id = int(gen_ids[step_idx].item())
                        step_logprobs.append(float(log_p[tok_id].item()))
                    if step_logprobs:
                        mean_logprob = sum(step_logprobs) / len(step_logprobs)
                return {"raw_text": raw_text, "answer_logprob": mean_logprob}

            gen_seq = self.model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
            )

        prompt_len = inputs["input_ids"].shape[1]
        gen_ids = gen_seq[0, prompt_len:]
        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        return {"raw_text": raw_text, "answer_logprob": None}


def print_wave2_comparison_table(results_dir: Path) -> None:
    """Print Wave-2 Architecture Gate comparison table when both Row 1 & Row 2 JSONs exist."""
    r1_path = results_dir / "row1_molmo3_zeroshot.json"
    r2_path = results_dir / "row2_qwen35_zeroshot.json"
    if not (r1_path.exists() and r2_path.exists()):
        return
    r1 = json.loads(r1_path.read_text())["headline_metrics"]
    r2 = json.loads(r2_path.read_text())["headline_metrics"]
    print("\n=== Wave 2 Architecture Gate: Zero-Shot Baseline Comparison ===")
    print(f"{'Metric':<32} | {'Molmo3-4B':>14} | {'Qwen3.5-4B':>14}")
    print("-" * 66)
    for key in ("finchart_acc", "grounded_G_plus_A_plus", "grounded_G_minus_A_plus", "table_retention_acc", "conf_err"):
        v1 = r1.get(key)
        v2 = r2.get(key)
        s1 = f"{v1:.4f}" if isinstance(v1, (int, float)) else "N/A"
        s2 = f"{v2:.4f}" if isinstance(v2, (int, float)) else "N/A"
        print(f"{key:<32} | {s1:>14} | {s2:>14}")


def main() -> None:
    from evals.run_eval import evaluate_bundle

    parser = argparse.ArgumentParser(description="Row 2: Zero-Shot Qwen3.5-4B + Verbal Self-Probing")
    parser.add_argument("--model-id", default="unsloth/Qwen3.5-4B")
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_RESULTS_DIR / "row2_qwen35_zeroshot.json",
    )
    parser.add_argument("--api-base-url", default=None)
    parser.add_argument("--max-samples-per-split", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--push-results-to-hf", default=None)
    args = parser.parse_args()

    predictor = None if args.api_base_url else UnslothQwen35Predictor(args.model_id, verbal_probe=True)
    summary = evaluate_bundle(
        row_id="row2_qwen35_zeroshot",
        model_label=f"{args.model_id} (Zero-Shot + Verbal Self-Probing)",
        bundle_dir=args.bundle_dir,
        output_json=args.output_json,
        predictor=predictor,
        api_base_url=args.api_base_url,
        api_model_name=args.model_id,
        verbal_confidence_prompt=True,
        max_samples_per_split=args.max_samples_per_split,
        batch_size=args.batch_size,
        enable_pixel_mask_probe=False,
        push_results_to_hf=args.push_results_to_hf,
    )
    print(json.dumps(summary["headline_metrics"], indent=2))
    print_wave2_comparison_table(args.output_json.parent)


if __name__ == "__main__":
    main()
