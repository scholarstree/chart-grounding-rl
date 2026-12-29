"""Light-mode local CPU visual inspector & Risk-Coverage plotter (0 MB VRAM).

Renders:
1. Crisp light-mode Risk-Coverage Curve & ViEBench 4-Quadrant summary figure from results/*.json.
2. Self-contained light-mode HTML side-by-side bounding-box & counterfactual pixel-mask viewer
   (plus optional Gradio server when [ui] extra is installed).
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
from pathlib import Path

from chart_grounding_rl.constants import DEFAULT_BUNDLE_DIR, DEFAULT_RESULTS_DIR, enforce_cpu_only

enforce_cpu_only()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from chart_grounding_rl.contract import GroundingBox, norm1000_to_pixel_box, parse_grounding_json
from evals.pixel_mask_probe import apply_counterfactual_mask


def draw_boxes_overlay(
    image_bytes: bytes,
    boxes: list[GroundingBox],
    color: tuple[int, int, int] = (220, 38, 38),
    width: int = 3,
) -> Image.Image:
    """Return a copy of image_bytes with [0, 1000]^4 boxes overlaid cleanly."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size
    for box in boxes:
        px0, py0, px1, py1 = norm1000_to_pixel_box(box, w, h)
        draw.rectangle([px0, py0, px1, py1], outline=color, width=width)
    return img


def _pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def plot_risk_coverage_curve(results_json: Path, output_png: Path) -> None:
    """Plot light-mode Risk-Coverage Curve (Accepted Accuracy vs. % Deferred) from a Wave 4 JSON."""
    payload = json.loads(results_json.read_text())
    curve = payload.get("risk_coverage_curve", [])
    if not curve:
        return

    defer_pcts = [pt["deferral_rate"] * 100.0 for pt in curve]
    acc_pcts = [pt["accepted_accuracy"] * 100.0 for pt in curve]

    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAFAFA")
    ax.plot(defer_pcts, acc_pcts, color="#1D4ED8", linewidth=2.4, marker="o", markersize=4)
    ax.set_title("Counterfactual Pixel-Mask Selective Routing (Risk-Coverage)", fontsize=12, pad=10, color="#111827")
    ax.set_xlabel("Deferred to Human Analyst (%)", fontsize=10, color="#374151")
    ax.set_ylabel("Accuracy on Auto-Accepted Subset (%)", fontsize=10, color="#374151")
    ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, facecolor="#FFFFFF")
    plt.close(fig)


def export_static_html_inspector(
    parquet_path: Path,
    output_html: Path,
    max_items: int = 12,
) -> Path:
    """Export a self-contained light-mode HTML inspector comparing Grounded vs. Counterfactually Masked charts."""
    table = pq.read_table(parquet_path)
    rows = table.to_pylist()
    cards: list[str] = []

    count = 0
    for row in rows:
        boxes, _, _ = parse_grounding_json(row.get("gt_boxes_json", "[]"))
        if not boxes:
            continue
        annotated = draw_boxes_overlay(row["image_bytes"], boxes)
        masked_bytes = apply_counterfactual_mask(row["image_bytes"], boxes, mode="gaussian_mean_blend")
        masked_img = Image.open(io.BytesIO(masked_bytes)).convert("RGB")

        b64_orig = _pil_to_b64(annotated)
        b64_mask = _pil_to_b64(masked_img)
        boxes_str = html.escape(json.dumps([b.to_dict() for b in boxes]))
        cards.append(
            f"""
            <div class="card">
              <div class="meta">
                <span class="badge">{html.escape(str(row['source']))}</span>
                <span class="id">{html.escape(str(row['sample_id']))}</span>
              </div>
              <p class="q"><strong>Question:</strong> {html.escape(str(row['question']))}</p>
              <p class="a"><strong>Gold Answer:</strong> <code>{html.escape(str(row['answer']))}</code></p>
              <p class="boxes"><strong>[0, 1000]^4 Boxes:</strong> <code>{boxes_str}</code></p>
              <div class="grid">
                <div>
                  <div class="cap">Original + Ground-Truth [0, 1000]^4 Evidence Boxes</div>
                  <img src="data:image/png;base64,{b64_orig}" />
                </div>
                <div>
                  <div class="cap">Counterfactual Pixel-Masked Probe Image (I_masked)</div>
                  <img src="data:image/png;base64,{b64_mask}" />
                </div>
              </div>
            </div>
            """
        )
        count += 1
        if count >= max_items:
            break

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>chart-grounding-rl | Side-by-Side Grounding & Counterfactual Mask Inspector</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #F8FAFC; color: #0F172A; margin: 0; padding: 28px; }}
  h1 {{ font-size: 22px; margin: 0 0 6px 0; }}
  .sub {{ color: #475569; font-size: 14px; margin-bottom: 24px; }}
  .card {{ background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 18px; margin-bottom: 20px; box-shadow: 0 1px 2px rgba(15,23,42,0.04); }}
  .meta {{ display: flex; gap: 10px; align-items: center; margin-bottom: 8px; }}
  .badge {{ background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; font-size: 12px; font-weight: 600; padding: 2px 8px; border-radius: 999px; }}
  .id {{ color: #64748B; font-size: 12px; font-family: monospace; }}
  .q, .a, .boxes {{ margin: 6px 0; font-size: 13.5px; line-height: 1.45; }}
  code {{ background: #F1F5F9; padding: 2px 6px; border-radius: 4px; font-size: 12.5px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 12px; }}
  .cap {{ font-size: 12px; font-weight: 600; color: #334155; margin-bottom: 6px; }}
  img {{ width: 100%; height: auto; border: 1px solid #E2E8F0; border-radius: 6px; }}
</style>
</head>
<body>
  <h1>chart-grounding-rl — Bounding-Box & Counterfactual Mask Inspector</h1>
  <div class="sub">Light-mode CPU inspection view | Normalized [0, 1000]^4 top-left coordinates</div>
  {''.join(cards)}
</body>
</html>"""
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(page, encoding="utf-8")
    return output_html


def main() -> None:
    parser = argparse.ArgumentParser(description="Light-mode local CPU visual inspector")
    parser.add_argument("--parquet", type=Path, default=DEFAULT_BUNDLE_DIR / "eval_grounded_stress.parquet")
    parser.add_argument("--output-html", type=Path, default=DEFAULT_RESULTS_DIR / "inspector_preview.html")
    parser.add_argument("--results-json", type=Path, default=DEFAULT_RESULTS_DIR / "row6_qwen35_twsg_masked_deferral.json")
    parser.add_argument("--max-items", type=int, default=12)
    args = parser.parse_args()

    if args.parquet.exists():
        out = export_static_html_inspector(args.parquet, args.output_html, max_items=args.max_items)
        print(f"Exported light-mode HTML inspector -> {out}")
    if args.results_json.exists():
        png_out = args.results_json.parent / "risk_coverage_curve.png"
        plot_risk_coverage_curve(args.results_json, png_out)
        print(f"Exported Risk-Coverage Curve -> {png_out}")


if __name__ == "__main__":
    main()
