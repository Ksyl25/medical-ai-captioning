"""Bounding-box rendering for chest X-ray detections."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from app.config import ANNOTATED_DIR
from app.utils import detections_to_dicts, ensure_output_dirs, timestamped_stem


COLORS = {
    "High": (220, 38, 38),
    "Medium": (245, 124, 0),
    "Low": (37, 99, 235),
    "No finding": (34, 197, 94),
}


def annotate_image(
    image_path: str | Path,
    detections: list[dict],
    output_path: str | Path | None = None,
) -> Path:
    ensure_output_dirs(ANNOTATED_DIR)
    image_path = Path(image_path)
    output = Path(output_path) if output_path else ANNOTATED_DIR / f"{timestamped_stem(image_path)}_annotated.png"

    with Image.open(image_path).convert("RGB") as image:
        draw = ImageDraw.Draw(image)
        font = _load_font()
        rows = detections_to_dicts(detections)
        drawable = [row for row in rows if row.get("class_name") != "No finding" and row.get("bbox")]

        if not drawable:
            color = COLORS["No finding"]
            draw.rectangle([4, 4, image.width - 5, image.height - 5], outline=color, width=4)
            _draw_label(draw, (8, 8), "No finding detected", color, font)
        else:
            for row in drawable:
                level = row.get("confidence_level", "Low")
                color = COLORS.get(level, COLORS["Low"])
                x1, y1, x2, y2 = row["bbox"]
                draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
                label = f"{row['class_name']} {row['confidence']:.0%} | {level}"
                _draw_label(draw, (x1, max(0, y1 - 22)), label, color, font)

        image.save(output)
    return output


def _load_font() -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", 16)
    except OSError:
        return ImageFont.load_default()


def _draw_label(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, color: tuple[int, int, int], font) -> None:
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font)
    pad = 3
    draw.rectangle(
        [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad],
        fill=color,
    )
    draw.text((x, y), text, fill=(255, 255, 255), font=font)

