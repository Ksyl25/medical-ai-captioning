"""Structured prompt generation for clinical report drafting."""

from __future__ import annotations

from app.config import CLASS_DESCRIPTIONS
from app.utils import detections_to_dicts


def build_medical_prompt(detections: list[dict], image_context: str = "Uploaded chest X-ray") -> str:
    rows = detections_to_dicts(detections)
    if not rows:
        findings_block = "- No localized abnormality was detected by the object detector."
    else:
        findings_block = "\n".join(_format_detection(row) for row in rows)

    return f"""You are assisting with a medical AI portfolio demo for chest X-ray interpretation.

Image context: {image_context}

YOLO detection findings:
{findings_block}

Write a cautious, structured report using exactly these sections:

SUMMARY
HIGH PRIORITY FINDINGS
UNCERTAIN FINDINGS
RECOMMENDATIONS
DISCLAIMER

Rules:
- Do not claim diagnostic certainty.
- Use terms such as possible, suspected, or may represent.
- Mention confidence and clinical priority for each relevant finding.
- Recommend radiologist confirmation in the recommendations and disclaimer.
- Do not add findings that are not supported by the detections above.
"""


def _format_detection(row: dict) -> str:
    class_name = row["class_name"]
    description = CLASS_DESCRIPTIONS.get(class_name, "Possible radiographic finding.")
    bbox = row.get("bbox", [])
    return (
        f"- {class_name}: confidence {row['confidence']:.1%}, "
        f"level {row['confidence_level']}, priority {row['clinical_priority']}, "
        f"bbox {bbox}. Clinical note: {description}"
    )

