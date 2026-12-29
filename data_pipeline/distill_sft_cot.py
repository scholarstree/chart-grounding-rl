"""CPU-only v2 SFT data upgrade:
1. Balances sft_400.parquet replay rows (30 DocVQA + 30 synthetic financial tables) by swapping
   30 DocVQA rows in sft_400 with 30 synthetic table rows from grpo_2000 (zero train/eval leakage).
2. Replaces RefChartQA boilerplate <think> traces in sft_400.parquet with rejection-sampled,
   step-by-step arithmetic <think> traces verified against exact gold answers via OpenRouter,
   while preserving pixel-exact ground-truth <grounding> boxes verbatim.
"""

from __future__ import annotations

import argparse
import base64
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from chart_grounding_rl.constants import DEFAULT_BUNDLE_DIR, enforce_cpu_only
from chart_grounding_rl.contract import (
    format_structured_output,
    parse_grounding_json,
    parse_structured_output,
)
from evals.run_eval import _resolve_api_key
from train.rewards import compute_accuracy_reward

enforce_cpu_only()


def _distill_one(
    client: httpx.Client,
    model_name: str,
    row: dict[str, Any],
) -> tuple[str, bool]:
    """Generate a concise, step-by-step <think> trace verified against row['answer']."""
    b64 = base64.b64encode(row["image_bytes"]).decode("ascii")
    gold_ans = str(row["answer"]).strip()
    prompt = (
        "Inspect the chart image and answer the question concisely in two XML tags:\n"
        "<think>Read the exact relevant bar/line values from the chart and show the brief arithmetic step(s) (under 65 words).</think>\n"
        "<answer>final numeric or categorical value only</answer>\n\n"
        f"Question: {row['question']}"
    )
    payload: dict[str, Any] = {
        "model": model_name,
        "temperature": 0.0,
        "max_tokens": 220,
        "reasoning": {"effort": "none"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }
    for attempt in range(4):
        try:
            resp = client.post("https://openrouter.ai/api/v1/chat/completions", json=payload)
            if resp.status_code == 400 and "reasoning" in payload:
                payload.pop("reasoning", None)
                resp = client.post("https://openrouter.ai/api/v1/chat/completions", json=payload)
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (2**attempt))
                continue
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"].get("content") or ""
            parsed = parse_structured_output(content)
            think = parsed.think.strip()
            ans = parsed.answer.strip()
            ok = (
                bool(think)
                and len(think.split()) <= 105
                and compute_accuracy_reward(ans, gold_ans, task_type=str(row.get("task_type", "numeric_qa"))) >= 0.999
            )
            if ok:
                return think, True
            break
        except (httpx.HTTPError, KeyError, IndexError, ValueError):
            time.sleep(1.5 * (2**attempt))
    return "", False


def main() -> None:
    parser = argparse.ArgumentParser(description="Upgrade sft_400.parquet with verified CoT + balanced table replay")
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--teacher-model", default="qwen/qwen4-35b-a3b")
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()

    sft_path = args.bundle_dir / "sft_400.parquet"
    grpo_path = args.bundle_dir / "grpo_2000.parquet"
    sft_table = pq.read_table(sft_path)
    grpo_table = pq.read_table(grpo_path)
    sft_rows = sft_table.to_pylist()
    grpo_rows = grpo_table.to_pylist()

    # 1) Balance table replay in sft_400: swap 30 DocVQA rows with 30 synthetic financial tables from grpo_2000
    sft_doc_idxs = [i for i, r in enumerate(sft_rows) if r["source"] in ("docvqa_replay", "table_replay_docvqa")]
    sft_synth_tbl = [i for i, r in enumerate(sft_rows) if r["source"] == "table_replay_synth"]
    grpo_synth_tbl = [i for i, r in enumerate(grpo_rows) if r["source"] == "table_replay_synth"]
    if len(sft_synth_tbl) < 30 and len(sft_doc_idxs) >= 60 and len(grpo_synth_tbl) >= 30:
        n_swap = 30 - len(sft_synth_tbl)
        for k in range(n_swap):
            si = sft_doc_idxs[-(k + 1)]
            gi = grpo_synth_tbl[k]
            sft_rows[si], grpo_rows[gi] = grpo_rows[gi], sft_rows[si]
        print(f"Swapped {n_swap} DocVQA <-> synthetic financial table rows between sft_400 and grpo_2000.")

    # 2) Distill verified step-by-step <think> traces for RefChartQA rows in sft_400
    ref_idxs = [
        i
        for i, r in enumerate(sft_rows)
        if r["source"] == "refchartqa_train" and "Grounded " in str(r.get("gold_response", ""))
    ]
    api_key = _resolve_api_key("https://openrouter.ai/api/v1")
    if not api_key or api_key == "EMPTY":
        raise RuntimeError("OPENROUTER_API_KEY not found in environment or ~/.env")

    client = httpx.Client(
        headers={
            "Authorization": f"Bearer {api_key}",
            "HTTP-Referer": "https://github.com/chart-grounding-rl",
            "X-Title": "chart-grounding-rl-sft-distill",
        },
        timeout=90.0,
        limits=httpx.Limits(max_connections=args.concurrency + 4, max_keepalive_connections=args.concurrency),
    )

    verified = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(
            tqdm(
                pool.map(lambda idx: (idx, *_distill_one(client, args.teacher_model, sft_rows[idx])), ref_idxs),
                total=len(ref_idxs),
                desc=f"Distill SFT CoT ({args.teacher_model})",
            )
        )

    for idx, think, ok in results:
        if ok:
            row = sft_rows[idx]
            gt_boxes, _, _ = parse_grounding_json(str(row["gt_boxes_json"]))
            row["gold_response"] = format_structured_output(gt_boxes, think, str(row["answer"]))
            verified += 1

    print(f"Verified & upgraded {verified}/{len(ref_idxs)} RefChartQA SFT rows with real step-by-step CoT.")

    pq.write_table(pa.Table.from_pylist(sft_rows, schema=sft_table.schema), sft_path, compression="zstd")
    pq.write_table(pa.Table.from_pylist(grpo_rows, schema=grpo_table.schema), grpo_path, compression="zstd")
    print("Updated sft_400.parquet and grpo_2000.parquet cleanly.")


if __name__ == "__main__":
    main()
