"""Single-pass TwSG XML output contract, coordinate conversions, and answer normalization."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

from chart_grounding_rl.constants import COORD_MAX, COORD_MIN

_GROUNDING_RE = re.compile(r"<grounding>\s*(.*?)\s*</grounding>", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
_CONFIDENCE_RE = re.compile(r"<confidence>\s*(.*?)\s*</confidence>", re.DOTALL | re.IGNORECASE)

_STRICT_ORDER_RE = re.compile(
    r"<grounding>.*?</grounding>\s*<think>.*?</think>\s*<answer>.*?</answer>",
    re.DOTALL | re.IGNORECASE,
)


@dataclass(frozen=True)
class GroundingBox:
    """A normalized [0, 1000]^4 bounding box with top-left origin."""

    x0: int
    y0: int
    x1: int
    y1: int
    label: str = ""

    def as_list(self) -> list[int]:
        return [self.x0, self.y0, self.x1, self.y1]

    def to_dict(self) -> dict[str, Any]:
        if self.label:
            return {"label": self.label, "box": self.as_list()}
        return {"box": self.as_list()}

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)

    @property
    def area(self) -> int:
        return max(0, self.x1 - self.x0) * max(0, self.y1 - self.y0)

    @property
    def area_fraction(self) -> float:
        return self.area / float(COORD_MAX * COORD_MAX)


@dataclass
class ParsedModelOutput:
    """Structured parse result for a single-pass TwSG model generation."""

    raw_text: str
    boxes: list[GroundingBox] = field(default_factory=list)
    think: str = ""
    answer: str = ""
    verbal_confidence: float | None = None
    has_all_tags_in_order: bool = False
    grounding_json_valid: bool = False
    all_coords_valid_ints: bool = False
    think_token_count: int = 0

    @property
    def is_strict_valid(self) -> bool:
        return (
            self.has_all_tags_in_order
            and self.grounding_json_valid
            and self.all_coords_valid_ints
            and len(self.boxes) > 0
            and len(self.answer.strip()) > 0
        )


def count_think_tokens(text: str) -> int:
    """Deterministic whitespace/punctuation subword-proxy token counter (<0.02 ms CPU)."""
    stripped = text.strip()
    if not stripped:
        return 0
    return len(stripped.split())


def is_valid_int_box(coords: Any) -> bool:
    """Return True iff coords is a 4-element sequence of ints with 0 <= x0 < x1 <= 1000, 0 <= y0 < y1 <= 1000."""
    if not isinstance(coords, (list, tuple)) or len(coords) != 4:
        return False
    for val in coords:
        if isinstance(val, bool) or not isinstance(val, int):
            return False
    x0, y0, x1, y1 = coords
    return (
        COORD_MIN <= x0 < x1 <= COORD_MAX
        and COORD_MIN <= y0 < y1 <= COORD_MAX
    )


def _coerce_box(coords: Any, label: str = "") -> tuple[GroundingBox | None, bool]:
    """Parse raw 4-sequence into GroundingBox and indicate whether it satisfied strict integer rules."""
    strict_ok = is_valid_int_box(coords)
    if not isinstance(coords, (list, tuple)) or len(coords) != 4:
        return None, False
    try:
        vals = [float(c) for c in coords]
        if any(math.isnan(v) or math.isinf(v) for v in vals):
            return None, False
        x0, y0, x1, y1 = [round(v) for v in vals]
    except (TypeError, ValueError):
        return None, False
    if not (COORD_MIN <= x0 < x1 <= COORD_MAX and COORD_MIN <= y0 < y1 <= COORD_MAX):
        return None, False
    return GroundingBox(x0=x0, y0=y0, x1=x1, y1=y1, label=str(label or "")), strict_ok


def parse_grounding_json(raw_grounding: str) -> tuple[list[GroundingBox], bool, bool]:
    """Parse JSON list inside <grounding>...</grounding>.

    Supports:
    - [{"label": "...", "box": [x0, y0, x1, y1]}]
    - [{"label": "...", "bbox_2d": [x0, y0, x1, y1]}]
    - [[x0, y0, x1, y1], ...]
    Returns (boxes, json_valid, all_coords_strict_valid_ints).
    """
    cleaned = raw_grounding.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return [], False, False

    if not isinstance(parsed, list):
        return [], False, False

    if len(parsed) == 0:
        return [], True, False

    boxes: list[GroundingBox] = []
    all_strict = True
    for item in parsed:
        if isinstance(item, dict):
            raw_coords = (
                item.get("box")
                if "box" in item
                else item.get("bbox_2d", item.get("bbox"))
            )
            label = str(item.get("label", item.get("name", "")))
            box, strict_ok = _coerce_box(raw_coords, label=label)
        elif isinstance(item, list):
            box, strict_ok = _coerce_box(item, label="")
        else:
            return [], True, False

        if box is None:
            all_strict = False
        else:
            boxes.append(box)
            if not strict_ok:
                all_strict = False

    return boxes, True, (all_strict and len(boxes) == len(parsed) and len(boxes) > 0)


def parse_structured_output(text: str) -> ParsedModelOutput:
    """Parse a full single-pass TwSG model response."""
    if not isinstance(text, str):
        return ParsedModelOutput(raw_text=str(text))

    g_matches = _GROUNDING_RE.findall(text)
    t_matches = _THINK_RE.findall(text)
    a_matches = _ANSWER_RE.findall(text)
    c_matches = _CONFIDENCE_RE.findall(text)

    in_order = (
        len(g_matches) == 1
        and len(t_matches) == 1
        and len(a_matches) == 1
        and bool(_STRICT_ORDER_RE.search(text))
    )

    boxes: list[GroundingBox] = []
    json_valid = False
    coords_strict = False
    if g_matches:
        boxes, json_valid, coords_strict = parse_grounding_json(g_matches[-1])

    think = t_matches[-1].strip() if t_matches else ""
    answer = a_matches[-1].strip() if a_matches else ""

    verbal_conf: float | None = None
    if c_matches:
        conf_num = extract_first_number(c_matches[-1])
        if conf_num is not None:
            if 1.0 < conf_num <= 100.0 and "%" in c_matches[-1]:
                conf_num /= 100.0
            verbal_conf = max(0.0, min(1.0, conf_num))

    return ParsedModelOutput(
        raw_text=text,
        boxes=boxes,
        think=think,
        answer=answer,
        verbal_confidence=verbal_conf,
        has_all_tags_in_order=in_order,
        grounding_json_valid=json_valid,
        all_coords_valid_ints=coords_strict,
        think_token_count=count_think_tokens(think),
    )


def format_structured_output(
    boxes: list[GroundingBox | dict[str, Any]],
    think: str,
    answer: str,
) -> str:
    """Serialize boxes, reasoning trace, and final answer into canonical TwSG XML."""
    serializable: list[dict[str, Any]] = []
    for b in boxes:
        if isinstance(b, GroundingBox):
            serializable.append(b.to_dict())
        elif isinstance(b, dict):
            serializable.append(b)
        else:
            raise TypeError(f"Unsupported box object: {type(b)}")
    grounding_str = json.dumps(serializable, ensure_ascii=True)
    return (
        f"<grounding>{grounding_str}</grounding>\n"
        f"<think>{think.strip()}</think>\n"
        f"<answer>{answer.strip()}</answer>"
    )


def clamp_valid_norm1000_box(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    label: str = "",
) -> GroundingBox:
    """Convert raw float [0, 1000] bounds into a guaranteed valid integer GroundingBox."""
    lx0, lx1 = sorted((x0, x1))
    ly0, ly1 = sorted((y0, y1))

    ix0 = max(COORD_MIN, min(COORD_MAX - 1, round(lx0)))
    ix1 = max(ix0 + 1, min(COORD_MAX, round(lx1)))
    if ix1 <= ix0:
        ix0 = max(COORD_MIN, ix1 - 1)

    iy0 = max(COORD_MIN, min(COORD_MAX - 1, round(ly0)))
    iy1 = max(iy0 + 1, min(COORD_MAX, round(ly1)))
    if iy1 <= iy0:
        iy0 = max(COORD_MIN, iy1 - 1)

    return GroundingBox(x0=ix0, y0=iy0, x1=ix1, y1=iy1, label=label)


def pixel_box_to_norm1000(
    box_xyxy_px: tuple[float, float, float, float] | list[float],
    width: int,
    height: int,
    label: str = "",
) -> GroundingBox:
    """Convert top-left-origin pixel coordinates (px0, py0, px1, py1) to [0, 1000]^4."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size ({width}, {height})")
    px0, py0, px1, py1 = box_xyxy_px
    nx0 = (px0 / float(width)) * COORD_MAX
    ny0 = (py0 / float(height)) * COORD_MAX
    nx1 = (px1 / float(width)) * COORD_MAX
    ny1 = (py1 / float(height)) * COORD_MAX
    return clamp_valid_norm1000_box(nx0, ny0, nx1, ny1, label=label)


def norm1000_to_pixel_box(
    box: GroundingBox | list[int] | tuple[int, int, int, int],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Convert [0, 1000]^4 normalized coordinates back to top-left pixel coordinates."""
    if isinstance(box, GroundingBox):
        x0, y0, x1, y1 = box.x0, box.y0, box.x1, box.y1
    else:
        x0, y0, x1, y1 = box
    px0 = max(0, min(width - 1, round((x0 / float(COORD_MAX)) * width)))
    py0 = max(0, min(height - 1, round((y0 / float(COORD_MAX)) * height)))
    px1 = max(px0 + 1, min(width, round((x1 / float(COORD_MAX)) * width)))
    py1 = max(py0 + 1, min(height, round((y1 / float(COORD_MAX)) * height)))
    return px0, py0, px1, py1


def matplotlib_display_bbox_to_norm1000(
    display_x0: float,
    display_y0: float,
    display_x1: float,
    display_y1: float,
    canvas_width: int,
    canvas_height: int,
    label: str = "",
) -> GroundingBox:
    """Convert Matplotlib display coordinates (bottom-left origin) to top-left [0, 1000]^4."""
    top_left_px0 = min(display_x0, display_x1)
    top_left_px1 = max(display_x0, display_x1)
    top_left_py0 = canvas_height - max(display_y0, display_y1)
    top_left_py1 = canvas_height - min(display_y0, display_y1)
    return pixel_box_to_norm1000(
        (top_left_px0, top_left_py0, top_left_px1, top_left_py1),
        width=canvas_width,
        height=canvas_height,
        label=label,
    )


_NUM_CLEAN_RE = re.compile(r"[$€£¥,\s]")
_NUM_EXTRACT_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def extract_first_number(text: str) -> float | None:
    """Extract numeric float value from model or benchmark answer string."""
    if not text:
        return None
    cleaned = _NUM_CLEAN_RE.sub("", text.strip())
    if cleaned.startswith("(") and cleaned.endswith(")"):
        inner = cleaned[1:-1]
        if _NUM_EXTRACT_RE.fullmatch(inner.rstrip("%")):
            cleaned = "-" + inner
    cleaned_no_pct = cleaned.rstrip("%")
    try:
        val = float(cleaned_no_pct)
        return None if (math.isnan(val) or math.isinf(val)) else val
    except ValueError:
        pass
    matches = _NUM_EXTRACT_RE.findall(cleaned)
    if not matches:
        return None
    try:
        val = float(matches[-1])
        return None if (math.isnan(val) or math.isinf(val)) else val
    except ValueError:
        return None


def normalize_categorical_answer(text: str) -> str:
    """Normalize boolean, multiple-choice, or short categorical string answers."""
    s = text.strip().lower()
    s = re.sub(r"^(?:the\s+answer\s+is|answer\s*:|option\s+)\s*", "", s).strip()
    s = s.strip(" .,:;\"'`()[]")
    bool_map = {
        "yes": "true",
        "true": "true",
        "t": "true",
        "correct": "true",
        "no": "false",
        "false": "false",
        "f": "false",
        "incorrect": "false",
    }
    if s in bool_map:
        return bool_map[s]
    mc_match = re.fullmatch(r"([a-f])(?:\s*[\.\)\-:]\s*.*)?", s)
    if mc_match and len(s) <= 3:
        return mc_match.group(1)
    return re.sub(r"\s+", " ", s)
