"""YOLO detector for VinBigData chest X-ray anomaly detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.config import CLASS_NAMES, DEFAULT_CHEST_XRAY_WEIGHTS
from app.utils import Detection, build_detection


class ChestXrayDetector:
    """Thin adapter around an Ultralytics YOLO object detection model."""

    def __init__(
        self,
        weights_path: str | Path = DEFAULT_CHEST_XRAY_WEIGHTS,
        confidence_threshold: float = 0.25,
        image_size: int = 640,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.confidence_threshold = confidence_threshold
        self.image_size = image_size
        self._model: Any | None = None

    @property
    def is_available(self) -> bool:
        return self.weights_path.exists()

    def load(self) -> None:
        if self._model is not None:
            return
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"Chest X-ray weights not found at {self.weights_path}. "
                "Place best.pt in models/chest_xray/ or pass --weights."
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("ultralytics is required for YOLO inference. Install requirements.txt.") from exc
        self._model = YOLO(str(self.weights_path))

    def predict(self, image_path: str | Path) -> list[Detection]:
        self.load()
        assert self._model is not None
        results = self._model.predict(
            source=str(image_path),
            conf=self.confidence_threshold,
            imgsz=self.image_size,
            verbose=False,
        )
        return parse_yolo_results(results)


def parse_yolo_results(results: Any) -> list[Detection]:
    detections: list[Detection] = []
    for result in results:
        boxes = getattr(result, "boxes", [])
        names = getattr(result, "names", None) or CLASS_NAMES
        for box in boxes:
            class_id = _to_scalar(box.cls)
            confidence = _to_scalar(box.conf)
            bbox = _to_list(box.xyxy)
            class_name = names[int(class_id)] if isinstance(names, dict) else names[int(class_id)]
            detections.append(build_detection(int(class_id), class_name, float(confidence), bbox))
    return detections


def _to_scalar(value: Any) -> float:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if hasattr(value, "tolist"):
        value = value.tolist()
    while isinstance(value, list):
        value = value[0]
    return float(value)


def _to_list(value: Any) -> list[float]:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if hasattr(value, "tolist"):
        value = value.tolist()
    while value and isinstance(value[0], list):
        value = value[0]
    return [float(item) for item in value]

