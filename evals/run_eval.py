"""Unified Evaluation Runner for Waves 2-4 (Local GPU Predictor or Remote SSH-Tunneled vLLM).

Enforces Hard Rule 5 (No Fake Metrics):
  Mock predictors (--mock-mode) are restricted strictly to temporary test outputs outside results/.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import httpx
import pyarrow.parquet as pq
from tqdm import tqdm

from chart_grounding_rl.constants import (
    DEFAULT_BUNDLE_DIR,
    DEFAULT_RESULTS_DIR,
    TWSG_SYSTEM_PROMPT,
    VERBAL_CONFIDENCE_ADDENDUM,
)
from chart_grounding_rl.contract import (
    GroundingBox,
    format_structured_output,
    parse_grounding_json,
    parse_structured_output,
)
from evals.metrics_viebench import SampleEvalRecord, aggregate_eval_metrics, grade_single_prediction
from evals.pixel_mask_probe import (
    apply_counterfactual_mask,
    crop_upscale_small_footnote,
    score_counterfactual_probe,
)

EVAL_SPLITS = {
    "finchart": "eval_finchart.parquet",
    "grounded_stress": "eval_grounded_stress.parquet",
    "table_retention": "eval_table_retention.parquet",
}


class PredictorProtocol(Protocol):
    def predict(self, image_bytes: bytes, question: str) -> dict[str, Any]: ...


def _read_key_from_home_env(key_names: tuple[str, ...]) -> str | None:
    """Silently read an API key from os.environ or ~/.env without logging its value."""
    for name in key_names:
        val = os.environ.get(name)
        if val and val.strip():
            return val.strip()
    env_path = Path.home() / ".env"
    if not env_path.exists():
        return None
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            if k.startswith("export "):
                k = k[len("export ") :].strip()
            if k in key_names:
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    except OSError:
        return None
    return None


def _resolve_api_key(base_url: str) -> str:
    if "openrouter.ai" in base_url.lower():
        return _read_key_from_home_env(("OPENROUTER_API_KEY", "OPENAI_API_KEY")) or "EMPTY"
    return _read_key_from_home_env(("OPENAI_API_KEY", "OPENROUTER_API_KEY")) or "EMPTY"


class OpenAICompatibleVLMPredictor:
    """HTTP client for OpenRouter / SSH-tunneled vLLM OpenAI-compatible multimodal endpoints."""

    def __init__(
        self,
        base_url: str,
        model_name: str,
        api_key: str = "EMPTY",
        verbal_confidence_prompt: bool = False,
        disable_hidden_reasoning: bool = True,
        concurrency: int = 12,
        timeout_s: float = 90.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.verbal_confidence_prompt = verbal_confidence_prompt
        self.disable_hidden_reasoning = disable_hidden_reasoning
        self.concurrency = max(1, concurrency)
        self.is_openrouter = "openrouter.ai" in self.base_url.lower()
        headers = {"Authorization": f"Bearer {api_key}"}
        if self.is_openrouter:
            headers["HTTP-Referer"] = "https://github.com/chart-grounding-rl"
            headers["X-Title"] = "chart-grounding-rl-eval"
        self.client = httpx.Client(
            headers=headers,
            timeout=timeout_s,
            limits=httpx.Limits(max_connections=self.concurrency + 4, max_keepalive_connections=self.concurrency),
        )

    def predict(self, image_bytes: bytes, question: str) -> dict[str, Any]:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        sys_prompt = TWSG_SYSTEM_PROMPT + (
            VERBAL_CONFIDENCE_ADDENDUM if self.verbal_confidence_prompt else ""
        )
        payload: dict[str, Any] = {
            "model": self.model_name,
            "temperature": 0.0,
            "max_tokens": 512,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": f"{sys_prompt}\n\nQuestion: {question}"},
                    ],
                }
            ],
        }
        if not self.is_openrouter:
            payload["logprobs"] = True
        elif self.disable_hidden_reasoning:
            payload["reasoning"] = {"effort": "none"}

        last_err: Exception | None = None
        for attempt in range(4):
            try:
                resp = self.client.post(f"{self.base_url}/chat/completions", json=payload)
                if resp.status_code == 400 and "reasoning" in payload:
                    payload.pop("reasoning", None)
                    resp = self.client.post(f"{self.base_url}/chat/completions", json=payload)
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (2**attempt))
                    continue
                resp.raise_for_status()
                data = resp.json()
                choice = data["choices"][0]
                content = choice["message"].get("content") or ""
                mean_lp: float | None = None
                lp_info = choice.get("logprobs") or {}
                tok_lps = [
                    float(t["logprob"])
                    for t in (lp_info.get("content") or [])
                    if isinstance(t, dict) and t.get("logprob") is not None
                ]
                if tok_lps:
                    mean_lp = sum(tok_lps) / len(tok_lps)
                return {"raw_text": content, "answer_logprob": mean_lp}
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                last_err = exc
                time.sleep(1.5 * (2**attempt))
        return {"raw_text": f"<grounding>[]</grounding>\n<think>API error: {type(last_err).__name__}</think>\n<answer></answer>", "answer_logprob": None}

    def predict_batch(self, items: list[tuple[bytes, str]]) -> list[dict[str, Any]]:
        if len(items) <= 1 or self.concurrency <= 1:
            return [self.predict(img_b, q) for img_b, q in items]
        with ThreadPoolExecutor(max_workers=min(self.concurrency, len(items))) as pool:
            return list(pool.map(lambda pair: self.predict(pair[0], pair[1]), items))


class MockSmokePredictor:
    """Deterministic CPU mock predictor ONLY for unit/integration tests outside results/."""

    def __init__(self, mode: str = "oracle") -> None:
        self.mode = mode
        self._current_row: dict[str, Any] = {}

    def set_row_context(self, row: dict[str, Any]) -> None:
        self._current_row = row

    def predict(self, image_bytes: bytes, question: str) -> dict[str, Any]:
        row = self._current_row
        gt_boxes, _, _ = parse_grounding_json(str(row.get("gt_boxes_json", "[]")))
        if not gt_boxes:
            gt_boxes = [GroundingBox(100, 100, 300, 400, label="region")]

        is_masked_call = image_bytes != row.get("image_bytes")
        if self.mode == "oracle":
            ans = "0.0" if is_masked_call else str(row.get("answer", "0"))
            lp = -1.8 if is_masked_call else -0.05
            return {
                "raw_text": format_structured_output(gt_boxes, "Verified grounded chart pixels.", ans),
                "answer_logprob": lp,
            }
        if self.mode == "shortcut_guesser":
            wrong_box = [GroundingBox(10, 10, 60, 60, label="wrong_corner")]
            return {
                "raw_text": format_structured_output(
                    wrong_box, "Guessed from text prior.", str(row.get("answer", "0"))
                )
                + "\n<confidence>0.94</confidence>",
                "answer_logprob": -0.10,
            }
        return {
            "raw_text": format_structured_output(
                [GroundingBox(5, 5, 45, 45, label="noise")], "Uncertain guess.", "-99999"
            )
            + "\n<confidence>0.91</confidence>",
            "answer_logprob": -0.20,
        }


def judge_equivalence_via_endpoint(
    judge_base_url: str,
    judge_model: str,
    question: str,
    gold_answer: str,
    pred_answer: str,
) -> bool:
    """Optional OpenAI-compatible judge check for free-form QA answers."""
    prompt = (
        "Reply ONLY 'YES' or 'NO'. Does the predicted answer match the gold answer "
        f"for the chart question within 1% numeric tolerance?\nQuestion: {question}\n"
        f"Gold: {gold_answer}\nPredicted: {pred_answer}"
    )
    resp = httpx.post(
        f"{judge_base_url.rstrip('/')}/chat/completions",
        json={
            "model": judge_model,
            "temperature": 0.0,
            "max_tokens": 5,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=30.0,
    )
    resp.raise_for_status()
    verdict = resp.json()["choices"][0]["message"]["content"].strip().upper()
    return verdict.startswith("YES")


def _select_stratified_rows(rows: list[dict[str, Any]], max_samples: int) -> list[dict[str, Any]]:
    """Deterministically select up to max_samples while preserving source balance and twin pairs."""
    if len(rows) <= max_samples:
        return rows

    by_source: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        src = f"{row.get('source', 'default')}::{row.get('task_type', 'default')}"
        by_source.setdefault(src, []).append(row)

    if len(by_source) == 1:
        return rows[:max_samples]

    selected: list[dict[str, Any]] = []
    sources = sorted(by_source.keys())
    per_src = max(2, max_samples // len(sources))
    # Round per_src down to even so paired twin rows stay complete
    per_src = per_src - (per_src % 2)

    for src in sources:
        bucket = by_source[src]
        if any(r.get("twin_group_id") for r in bucket):
            # Group by twin_group_id so we never split a pair
            pairs: dict[str, list[dict[str, Any]]] = {}
            for r in bucket:
                pid = str(r.get("twin_group_id") or r.get("sample_id"))
                pairs.setdefault(pid, []).append(r)
            taken = 0
            for pid in sorted(pairs.keys()):
                grp = pairs[pid]
                if taken + len(grp) > per_src:
                    break
                selected.extend(grp)
                taken += len(grp)
        else:
            selected.extend(bucket[:per_src])

    return selected[:max_samples]


def evaluate_bundle(
    row_id: str,
    model_label: str,
    bundle_dir: Path,
    output_json: Path,
    predictor: PredictorProtocol | None = None,
    api_base_url: str | None = None,
    api_model_name: str = "unsloth/Qwen3.5-4B",
    verbal_confidence_prompt: bool = False,
    enable_pixel_mask_probe: bool = False,
    enable_footnote_2x_crop: bool = True,
    judge_base_url: str | None = None,
    judge_model: str = "Qwen/Qwen2.5-7B-Instruct",
    max_samples_per_split: int | None = None,
    batch_size: int = 1,
    concurrency: int = 12,
    push_results_to_hf: str | None = None,
) -> dict[str, Any]:
    """Run deterministic evaluation across all 3 locked Parquet splits and emit traceable JSON."""
    if isinstance(predictor, MockSmokePredictor):
        resolved_out = output_json.resolve()
        resolved_results = DEFAULT_RESULTS_DIR.resolve()
        if str(resolved_out).startswith(str(resolved_results)):
            raise ValueError(
                "Hard Rule 5 violation prevented: MockSmokePredictor cannot write inside results/."
            )

    if predictor is None:
        if not api_base_url:
            raise ValueError("Provide either a local Predictor instance or --api-base-url.")
        predictor = OpenAICompatibleVLMPredictor(
            base_url=api_base_url,
            model_name=api_model_name,
            api_key=_resolve_api_key(api_base_url),
            verbal_confidence_prompt=verbal_confidence_prompt,
            concurrency=concurrency,
        )

    split_summaries: dict[str, Any] = {}
    all_records: list[SampleEvalRecord] = []
    t0 = time.time()

    for split_key, fname in EVAL_SPLITS.items():
        fpath = bundle_dir / fname
        if not fpath.exists():
            continue
        rows = pq.read_table(fpath).to_pylist()
        if max_samples_per_split is not None:
            rows = _select_stratified_rows(rows, max_samples_per_split)

        split_records: list[SampleEvalRecord] = []
        use_batch = (
            batch_size > 1
            and not isinstance(predictor, MockSmokePredictor)
            and hasattr(predictor, "predict_batch")
        )
        if use_batch and not enable_pixel_mask_probe:
            pbar = tqdm(total=len(rows), desc=f"Eval [{split_key}] (bs={batch_size})", leave=False)
            for start in range(0, len(rows), batch_size):
                chunk = rows[start : start + batch_size]
                preds = predictor.predict_batch([(r["image_bytes"], r["question"]) for r in chunk])
                for row, pred in zip(chunk, preds):
                    raw_text = str(pred["raw_text"])
                    rec = grade_single_prediction(
                        sample_row=row,
                        raw_output=raw_text,
                        override_confidence=None,
                        deferred=False,
                    )
                    if (not rec.strict_correct) and judge_base_url:
                        parsed_ans = parse_structured_output(raw_text).answer or raw_text
                        if judge_equivalence_via_endpoint(
                            judge_base_url, judge_model, row["question"], row["answer"], parsed_ans
                        ):
                            rec.strict_correct = True
                            rec.relaxed_correct = True
                    split_records.append(rec)
                    all_records.append(rec)
                pbar.update(len(chunk))
            pbar.close()
        elif use_batch and enable_pixel_mask_probe:
            pbar = tqdm(total=len(rows), desc=f"Eval+Mask [{split_key}] (bs={batch_size})", leave=False)
            for start in range(0, len(rows), batch_size):
                chunk = rows[start : start + batch_size]
                orig_preds = predictor.predict_batch([(r["image_bytes"], r["question"]) for r in chunk])
                masked_items: list[tuple[bytes, str]] = []
                parsed_list = []
                for row, pred in zip(chunk, orig_preds):
                    raw_text = str(pred["raw_text"])
                    parsed = parse_structured_output(raw_text)
                    parsed_list.append((raw_text, parsed, pred.get("answer_logprob")))
                    masked_bytes = apply_counterfactual_mask(row["image_bytes"], parsed.boxes)
                    masked_items.append((masked_bytes, row["question"]))
                masked_preds = predictor.predict_batch(masked_items)
                for row, (raw_text, _parsed, orig_lp), m_pred in zip(chunk, parsed_list, masked_preds):
                    probe_res = score_counterfactual_probe(
                        orig_raw_output=raw_text,
                        masked_raw_output=str(m_pred["raw_text"]),
                        task_type=str(row.get("task_type", "numeric_qa")),
                        orig_logprob=orig_lp,
                        masked_logprob=m_pred.get("answer_logprob"),
                        used_footnote_crop=False,
                    )
                    rec = grade_single_prediction(
                        sample_row=row,
                        raw_output=raw_text,
                        override_confidence=probe_res.calibrated_confidence,
                        deferred=probe_res.action == "DEFER_TO_ANALYST",
                    )
                    if (not rec.strict_correct) and judge_base_url:
                        parsed_ans = parse_structured_output(raw_text).answer or raw_text
                        if judge_equivalence_via_endpoint(
                            judge_base_url, judge_model, row["question"], row["answer"], parsed_ans
                        ):
                            rec.strict_correct = True
                            rec.relaxed_correct = True
                    split_records.append(rec)
                    all_records.append(rec)
                pbar.update(len(chunk))
            pbar.close()
        else:
            for row in tqdm(rows, desc=f"Eval [{split_key}]", leave=False):
                if isinstance(predictor, MockSmokePredictor):
                    predictor.set_row_context(row)

                pred = predictor.predict(row["image_bytes"], row["question"])
                raw_text = str(pred["raw_text"])
                orig_lp = pred.get("answer_logprob")

                override_conf: float | None = None
                deferred = False

                if enable_pixel_mask_probe:
                    parsed = parse_structured_output(raw_text)
                    used_crop = False
                    if enable_footnote_2x_crop and parsed.boxes:
                        crop_bytes = crop_upscale_small_footnote(row["image_bytes"], parsed.boxes)
                        if crop_bytes is not None:
                            used_crop = True
                            crop_pred = predictor.predict(crop_bytes, row["question"])
                            crop_parsed = parse_structured_output(str(crop_pred["raw_text"]))
                            if crop_parsed.answer:
                                raw_text = format_structured_output(
                                    parsed.boxes,
                                    parsed.think or crop_parsed.think,
                                    crop_parsed.answer,
                                )
                                parsed = parse_structured_output(raw_text)

                    masked_bytes = apply_counterfactual_mask(row["image_bytes"], parsed.boxes)
                    masked_pred = predictor.predict(masked_bytes, row["question"])
                    probe_res = score_counterfactual_probe(
                        orig_raw_output=raw_text,
                        masked_raw_output=str(masked_pred["raw_text"]),
                        task_type=str(row.get("task_type", "numeric_qa")),
                        orig_logprob=orig_lp,
                        masked_logprob=masked_pred.get("answer_logprob"),
                        used_footnote_crop=used_crop,
                    )
                    override_conf = probe_res.calibrated_confidence
                    deferred = probe_res.action == "DEFER_TO_ANALYST"

                rec = grade_single_prediction(
                    sample_row=row,
                    raw_output=raw_text,
                    override_confidence=override_conf,
                    deferred=deferred,
                )

                if (not rec.strict_correct) and judge_base_url:
                    parsed_ans = parse_structured_output(raw_text).answer or raw_text
                    if judge_equivalence_via_endpoint(
                        judge_base_url, judge_model, row["question"], row["answer"], parsed_ans
                    ):
                        rec.strict_correct = True
                        rec.relaxed_correct = True

                split_records.append(rec)
                all_records.append(rec)

        split_summaries[split_key] = aggregate_eval_metrics(split_records)

    overall = aggregate_eval_metrics(all_records)
    fc = split_summaries.get("finchart", {})
    gs = split_summaries.get("grounded_stress", {})
    tr = split_summaries.get("table_retention", {})
    gs_vb = gs.get("viebench", {})

    payload = {
        "row_id": row_id,
        "model_label": model_label,
        "pixel_mask_probe_enabled": enable_pixel_mask_probe,
        "elapsed_seconds": round(time.time() - t0, 2),
        "headline_metrics": {
            "finchart_acc": fc.get("strict_acc"),
            "finchart_relaxed_acc": fc.get("relaxed_acc"),
            "paired_twin_acc_plus": gs.get("paired_twin_acc_plus"),
            "grounded_G_plus_A_plus": gs_vb.get("G+A+"),
            "grounded_G_minus_A_plus": gs_vb.get("G-A+"),
            "grounded_G_plus_A_minus": gs_vb.get("G+A-"),
            "grounded_G_minus_A_minus": gs_vb.get("G-A-"),
            "grounded_mean_iou": gs_vb.get("mean_iou"),
            "table_retention_acc": tr.get("strict_acc"),
            "conf_err": overall.get("conf_err"),
            "selective_auroc": overall.get("selective_auroc"),
            "deferral_rate": overall.get("deferral_rate"),
            "accepted_subset_acc": overall.get("accepted_subset_acc"),
        },
        "splits": split_summaries,
        "overall": overall,
        "risk_coverage_curve": overall.get("risk_coverage_curve", []),
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if push_results_to_hf:
        from hub.push_artifacts import push_results_to_hf as sync_hf

        sync_hf(output_json.parent, repo_id=push_results_to_hf)

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Chart Grounding & Counterfactual Evaluation Harness")
    parser.add_argument("--row-id", default="row5_qwen35_twsg_grpo")
    parser.add_argument("--model-path", default="checkpoints/stage2_twsg_grpo")
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--api-base-url", default=None, help="Remote OpenAI-compatible vLLM URL")
    parser.add_argument("--judge-base-url", default=None, help="Optional OpenAI-compatible judge URL")
    parser.add_argument("--enable-pixel-mask-probe", action="store_true")
    parser.add_argument("--verbal-confidence-prompt", action="store_true")
    parser.add_argument("--mock-mode", choices=["oracle", "shortcut_guesser", "random"], default=None)
    parser.add_argument("--max-samples-per-split", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=12, help="Concurrent HTTP workers for OpenRouter/vLLM API mode")
    parser.add_argument("--push-results-to-hf", default=None)
    args = parser.parse_args()

    out_json = args.output_json or (DEFAULT_RESULTS_DIR / f"{args.row_id}.json")
    predictor: PredictorProtocol | None = None
    if args.mock_mode:
        predictor = MockSmokePredictor(mode=args.mock_mode)
    elif not args.api_base_url:
        from baselines.eval_qwen35_zero_shot import UnslothQwen35Predictor

        predictor = UnslothQwen35Predictor(
            model_path=args.model_path,
            verbal_probe=args.verbal_confidence_prompt,
            compute_logprobs=args.enable_pixel_mask_probe,
        )

    effective_bs = max(args.batch_size, args.concurrency) if args.api_base_url else args.batch_size
    summary = evaluate_bundle(
        row_id=args.row_id,
        model_label=args.model_path,
        bundle_dir=args.bundle_dir,
        output_json=out_json,
        predictor=predictor,
        api_base_url=args.api_base_url,
        api_model_name=args.model_path,
        verbal_confidence_prompt=args.verbal_confidence_prompt,
        enable_pixel_mask_probe=args.enable_pixel_mask_probe,
        judge_base_url=args.judge_base_url,
        max_samples_per_split=args.max_samples_per_split,
        batch_size=effective_bs,
        concurrency=args.concurrency,
        push_results_to_hf=args.push_results_to_hf,
    )
    print(json.dumps(summary["headline_metrics"], indent=2))


if __name__ == "__main__":
    main()
