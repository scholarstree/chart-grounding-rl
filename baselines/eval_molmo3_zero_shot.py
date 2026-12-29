"""Wave 2 (Row 1): Zero-shot evaluation of allenai/Molmo3-4B on the locked Parquet bundle.

Supports both direct Hugging Face / GPU execution on RunPod and remote OpenAI-compatible
vLLM endpoints (--api-base-url http://127.0.0.1:8000/v1).
"""

from __future__ import annotations

import argparse
import io
import json
import re
from pathlib import Path
from typing import Any

from PIL import Image

from chart_grounding_rl.constants import DEFAULT_BUNDLE_DIR, DEFAULT_RESULTS_DIR
from chart_grounding_rl.contract import (
    GroundingBox,
    clamp_valid_norm1000_box,
    format_structured_output,
    parse_structured_output,
)

_MOLMO_POINT_RE = re.compile(
    r'<point\b[^>]*?\bx=["\']([\d.]+)["\'][^>]*?\by=["\']([\d.]+)["\'][^>]*?>',
    re.IGNORECASE,
)
_MOLMO_MULTI_X_RE = re.compile(r'\bx(\d+)=["\']([\d.]+)["\']', re.IGNORECASE)
_MOLMO_MULTI_Y_RE = re.compile(r'\by(\d+)=["\']([\d.]+)["\']', re.IGNORECASE)


def molmo_points_to_boxes(raw_text: str, half_window: int = 22) -> list[GroundingBox]:
    """Convert Molmo 0-100 point tags into small [0, 1000]^4 proxy boxes around each point."""
    boxes: list[GroundingBox] = []
    for idx, (sx, sy) in enumerate(_MOLMO_POINT_RE.findall(raw_text)):
        cx = float(sx) * 10.0
        cy = float(sy) * 10.0
        boxes.append(
            clamp_valid_norm1000_box(
                cx - half_window,
                cy - half_window,
                cx + half_window,
                cy + half_window,
                label=f"molmo_point_{idx}",
            )
        )
    xs = {k: float(v) * 10.0 for k, v in _MOLMO_MULTI_X_RE.findall(raw_text)}
    ys = {k: float(v) * 10.0 for k, v in _MOLMO_MULTI_Y_RE.findall(raw_text)}
    for k in sorted(set(xs) & set(ys)):
        cx, cy = xs[k], ys[k]
        boxes.append(
            clamp_valid_norm1000_box(
                cx - half_window,
                cy - half_window,
                cx + half_window,
                cy + half_window,
                label=f"molmo_multipoint_{k}",
            )
        )
    return boxes


def normalize_molmo_output(raw_text: str) -> str:
    """Normalize Molmo3 output into the TwSG XML evaluation schema if needed."""
    parsed = parse_structured_output(raw_text)
    if parsed.boxes and parsed.answer:
        return raw_text

    point_boxes = molmo_points_to_boxes(raw_text)
    answer_text = parsed.answer if parsed.answer else raw_text.splitlines()[-1].strip()
    answer_text = re.sub(r"<[^>]+>", "", answer_text).strip() or "N/A"
    return format_structured_output(
        boxes=point_boxes,
        think="MolmoPoint zero-shot spatial localization.",
        answer=answer_text,
    )


class LocalMolmo3Predictor:
    """bf16 Transformers predictor for allenai/Molmo3-4B on RunPod GPU."""

    # Revision supporting transformers < 5.26 with trust_remote_code=True (from Molmo3-4B README)
    COMPAT_REVISION = "652d8f8166420a34bab1cde0a841290eb1c43f4d"

    def __init__(self, model_id: str = "allenai/Molmo3-4B") -> None:
        import torch
        import transformers
        from packaging.version import Version
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_id = model_id
        use_compat = Version(transformers.__version__) < Version("5.26.0")
        load_kwargs: dict[str, Any] = {"trust_remote_code": True}
        if use_compat:
            load_kwargs["revision"] = self.COMPAT_REVISION

        self.processor = AutoProcessor.from_pretrained(model_id, **load_kwargs)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            **load_kwargs,
        )
        self.model.eval()

    def predict(self, image_bytes: bytes, question: str) -> dict[str, Any]:
        import torch

        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        w, h = img.size
        prompt = (
            "Point to the relevant chart bars, markers, or table cells needed to answer the question, "
            "then provide the final concise answer inside <answer>...</answer>.\n"
            f"Question: {question}"
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        inputs = self.processor(
            text=text,
            images=[img],
            return_tensors="pt",
        )
        inputs.pop("video_metadata", None)
        inputs = {k: (v.to(self.model.device) if hasattr(v, "to") else v) for k, v in inputs.items()}

        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                return_dict_in_generate=True,
            )

        ids = out.sequences[:, inputs["input_ids"].shape[1] :]
        grounding_row = None
        if hasattr(out, "grounding") and out.grounding is not None:
            grounding_row = out.grounding[0] if isinstance(out.grounding, (list, tuple)) else out.grounding

        boxes: list[GroundingBox] = []
        raw_text = ""
        try:
            doc = self.processor.decode(
                ids[0],
                grounding=grounding_row,
                images=[img],
                mode="structured",
            )
            raw_text = str(doc.get("text", ""))
            for idx, elem in enumerate(doc.get("multi_modal") or []):
                label = str(elem.get("label") or f"molmo_{idx}")
                coords = elem.get("coordinates") or []
                for c in coords:
                    if not isinstance(c, dict):
                        continue
                    # Handle normalized or pixel bbox/point coordinates returned by Molmo3
                    if "normalized_bbox" in c and len(c["normalized_bbox"]) == 4:
                        x0, y0, x1, y1 = [float(v) * 1000.0 for v in c["normalized_bbox"]]
                        boxes.append(clamp_valid_norm1000_box(x0, y0, x1, y1, label=label))
                    elif "bbox" in c and len(c["bbox"]) == 4:
                        bx0, by0, bx1, by1 = [float(v) for v in c["bbox"]]
                        boxes.append(
                            clamp_valid_norm1000_box(
                                (bx0 / w) * 1000.0,
                                (by0 / h) * 1000.0,
                                (bx1 / w) * 1000.0,
                                (by1 / h) * 1000.0,
                                label=label,
                            )
                        )
                    elif "normalized_point" in c and len(c["normalized_point"]) >= 2:
                        cx = float(c["normalized_point"][0]) * 1000.0
                        cy = float(c["normalized_point"][1]) * 1000.0
                        boxes.append(clamp_valid_norm1000_box(cx - 28.0, cy - 28.0, cx + 28.0, cy + 28.0, label=label))
                    elif "point" in c and len(c["point"]) >= 2:
                        cx = (float(c["point"][0]) / float(w)) * 1000.0
                        cy = (float(c["point"][1]) / float(h)) * 1000.0
                        boxes.append(clamp_valid_norm1000_box(cx - 28.0, cy - 28.0, cx + 28.0, cy + 28.0, label=label))
                    elif "x" in c and "y" in c:
                        xv, yv = float(c["x"]), float(c["y"])
                        cx = xv * 1000.0 if xv <= 1.0 else (xv / float(w)) * 1000.0
                        cy = yv * 1000.0 if yv <= 1.0 else (yv / float(h)) * 1000.0
                        boxes.append(clamp_valid_norm1000_box(cx - 28.0, cy - 28.0, cx + 28.0, cy + 28.0, label=label))
        except TypeError:
            raw_text = self.processor.tokenizer.decode(ids[0], skip_special_tokens=True)

        if boxes:
            parsed = parse_structured_output(raw_text)
            ans_text = parsed.answer if parsed.answer else raw_text.splitlines()[-1].strip()
            ans_text = re.sub(r"<[^>]+>", "", ans_text).strip() or "N/A"
            return {
                "raw_text": format_structured_output(boxes, "Molmo3-4B MolmoPoint head grounding.", ans_text),
                "answer_logprob": None,
            }

        return {"raw_text": normalize_molmo_output(raw_text), "answer_logprob": None}


def main() -> None:
    from evals.run_eval import evaluate_bundle

    parser = argparse.ArgumentParser(description="Row 1: Zero-Shot Molmo3-4B Architecture Gate")
    parser.add_argument("--model-id", default="allenai/Molmo3-4B")
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_RESULTS_DIR / "row1_molmo3_zeroshot.json",
    )
    parser.add_argument("--api-base-url", default=None, help="Optional remote OpenAI-compatible vLLM endpoint")
    parser.add_argument("--max-samples-per-split", type=int, default=None)
    parser.add_argument("--push-results-to-hf", default=None)
    args = parser.parse_args()

    predictor = None if args.api_base_url else LocalMolmo3Predictor(args.model_id)
    summary = evaluate_bundle(
        row_id="row1_molmo3_zeroshot",
        model_label=f"{args.model_id} (Zero-Shot)",
        bundle_dir=args.bundle_dir,
        output_json=args.output_json,
        predictor=predictor,
        api_base_url=args.api_base_url,
        api_model_name=args.model_id,
        max_samples_per_split=args.max_samples_per_split,
        enable_pixel_mask_probe=False,
        push_results_to_hf=args.push_results_to_hf,
    )
    print(json.dumps(summary["headline_metrics"], indent=2))


if __name__ == "__main__":
    main()
