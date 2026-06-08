"""CLI inference pipeline: image -> YOLO -> annotation -> prompt -> report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.config import ANNOTATED_DIR, DEFAULT_CHEST_XRAY_WEIGHTS, REPORTS_DIR
from app.detectors.chest_xray_detector import ChestXrayDetector
from app.prompt_builder import build_medical_prompt
from app.report_generator import generate_report
from app.utils import detections_to_dicts, ensure_output_dirs, timestamped_stem
from app.visualization import annotate_image


def analyze_image(
    image_path: str | Path,
    weights_path: str | Path = DEFAULT_CHEST_XRAY_WEIGHTS,
    prefer_medgemma: bool = True,
    confidence_threshold: float = 0.25,
) -> dict:
    ensure_output_dirs(ANNOTATED_DIR, REPORTS_DIR)
    detector = ChestXrayDetector(weights_path=weights_path, confidence_threshold=confidence_threshold)
    detections = detector.predict(image_path)
    detection_rows = detections_to_dicts(detections)

    stem = timestamped_stem(image_path)
    annotated_path = annotate_image(image_path, detection_rows, ANNOTATED_DIR / f"{stem}_annotated.png")
    prompt = build_medical_prompt(detection_rows, image_context=Path(image_path).name)
    report_result = generate_report(detection_rows, prompt, image_path=str(annotated_path), prefer_medgemma=prefer_medgemma)
    report_path = REPORTS_DIR / f"{stem}_report.txt"
    report_path.write_text(report_result.report, encoding="utf-8")

    metadata_path = REPORTS_DIR / f"{stem}_detections.json"
    metadata_path.write_text(json.dumps(detection_rows, indent=2), encoding="utf-8")

    return {
        "image": str(image_path),
        "annotated_image": str(annotated_path),
        "report": str(report_path),
        "detections": detection_rows,
        "generator": report_result.generator,
        "status": report_result.status,
        "metadata": str(metadata_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run chest X-ray anomaly detection and report generation.")
    parser.add_argument("--image", required=True, help="Path to the chest X-ray image.")
    parser.add_argument("--weights", default=str(DEFAULT_CHEST_XRAY_WEIGHTS), help="Path to YOLO best.pt weights.")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold.")
    parser.add_argument("--no-medgemma", action="store_true", help="Force rule-based report generation.")
    args = parser.parse_args()

    result = analyze_image(
        args.image,
        weights_path=args.weights,
        confidence_threshold=args.conf,
        prefer_medgemma=not args.no_medgemma,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

