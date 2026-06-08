# Architecture

## Current Scope

The implemented modality is chest X-ray anomaly detection using a YOLOv8m model trained on VinBigData-derived YOLO annotations.

## Pipeline

```text
Chest X-ray upload
  -> app.detectors.chest_xray_detector.ChestXrayDetector
  -> YOLO predictions
  -> Detection objects
  -> confidence classification
  -> clinical priority classification
  -> app.visualization.annotate_image
  -> app.prompt_builder.build_medical_prompt
  -> app.report_generator.generate_report
  -> results/annotated and results/reports
```

## Modality Layout

```text
models/
  chest_xray/
  bone_xray/
  brain_mri/

app/detectors/
  chest_xray_detector.py
  bone_xray_detector.py
  brain_mri_detector.py
```

The future detectors should return the same detection schema:

```json
{
  "class_id": 12,
  "class_name": "Pneumothorax",
  "confidence": 0.81,
  "confidence_level": "High",
  "bbox": [1.2, 2.3, 50.4, 60.5],
  "clinical_priority": "Urgent"
}
```

## Confidence Levels

| Level | Rule |
| --- | --- |
| High | confidence >= 0.70 |
| Medium | confidence >= 0.45 and < 0.70 |
| Low | confidence < 0.45 |

## Clinical Priority

Urgent examples:

- Pneumothorax
- Pleural Effusion
- High-confidence Cardiomegaly

Other medium or high confidence findings are marked Moderate. Low confidence findings and No finding are marked Low.

## Report Generation

MedGemma is optional. The application first checks for `HF_TOKEN` and attempts MedGemma only when enabled. Any unavailable dependency, gated model access issue, missing token, or memory problem falls back to the rule-based generator.

