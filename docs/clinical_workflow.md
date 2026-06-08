# Clinical Workflow

```text
Chest X-ray
  -> YOLO Detection
  -> Confidence Analysis
  -> Annotated Visualization
  -> Prompt Generation
  -> MedGemma / Rule-Based Generator
  -> Clinical Report
```

## 1. Chest X-ray Upload

The user uploads a chest X-ray image through Streamlit or passes a local path through the CLI.

## 2. YOLO Detection

The chest X-ray detector loads the trained YOLOv8m weights from `models/chest_xray/best.pt` and returns bounding boxes, labels, and confidence scores.

## 3. Confidence Analysis

Each finding is assigned a confidence level:

- High: confidence >= 0.70
- Medium: confidence >= 0.45
- Low: confidence < 0.45

## 4. Clinical Priority

Potentially urgent outputs include pneumothorax, pleural effusion, and high-confidence cardiomegaly. This priority is only a demo signal and is not a clinical triage decision.

## 5. Annotated Visualization

Bounding boxes are rendered with:

- Red: High confidence
- Orange: Medium confidence
- Blue: Low confidence
- Green: No finding

Annotated images are saved to `results/annotated/`.

## 6. Prompt Generation

The prompt lists findings, confidence, clinical priority, and bounding boxes. It instructs the report generator to avoid diagnostic certainty and recommend radiologist confirmation.

## 7. Report Generation

The app attempts MedGemma when enabled and available. If the token, dependencies, gated model access, or memory are unavailable, it automatically produces a rule-based report.

Reports are saved to `results/reports/`.

## 8. Radiologist Confirmation

Every output is a draft decision-support artifact. A qualified radiologist must confirm findings before any medical action.

