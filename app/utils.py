"""Shared helpers for detections, confidence labels, and file output."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

from app.config import (
    CONFIDENCE_HIGH,
    CONFIDENCE_MEDIUM,
    HIGH_CONFIDENCE_URGENT_FINDINGS,
    URGENT_FINDINGS,
)


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    confidence_level: str
    bbox: list[float]
    clinical_priority: str

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_class_name(name: str) -> str:
    return name.replace("_", " ").strip()


def classify_confidence(confidence: float) -> str:
    if confidence >= CONFIDENCE_HIGH:
        return "High"
    if confidence >= CONFIDENCE_MEDIUM:
        return "Medium"
    return "Low"


def clinical_priority(class_name: str, confidence: float) -> str:
    normalized = normalize_class_name(class_name)
    level = classify_confidence(confidence)
    if normalized in URGENT_FINDINGS:
        return "Urgent"
    if normalized in HIGH_CONFIDENCE_URGENT_FINDINGS and level == "High":
        return "Urgent"
    if normalized == "No finding" or level == "Low":
        return "Low"
    return "Moderate"


def build_detection(class_id: int, class_name: str, confidence: float, bbox: Iterable[float]) -> Detection:
    normalized_name = normalize_class_name(class_name)
    confidence_value = float(confidence)
    return Detection(
        class_id=int(class_id),
        class_name=normalized_name,
        confidence=round(confidence_value, 4),
        confidence_level=classify_confidence(confidence_value),
        bbox=[round(float(value), 2) for value in bbox],
        clinical_priority=clinical_priority(normalized_name, confidence_value),
    )


def ensure_output_dirs(*paths: Path) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def timestamped_stem(image_path: str | Path) -> str:
    stem = Path(image_path).stem
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{stem}_{stamp}"


def detections_to_dicts(detections: Iterable[Detection | dict]) -> list[dict]:
    rows = []
    for detection in detections:
        rows.append(detection.to_dict() if isinstance(detection, Detection) else dict(detection))
    return rows

