# medical-ai-captioning

Professional portfolio project for chest X-ray anomaly detection and cautious medical report generation.

This repository was built from an existing medical captioning notebook, project report, and YOLO training runs. It reuses the trained VinBigData YOLO outputs and does not retrain models.

![Example YOLO prediction](docs/screenshots/example_prediction.jpg)

## Overview

The project implements an end-to-end demo pipeline:

1. Upload a chest X-ray image.
2. Run YOLO anomaly detection.
3. Render bounding boxes with confidence-aware colors.
4. Classify confidence and clinical priority.
5. Build a structured medical prompt.
6. Generate a report with MedGemma when available.
7. Fall back to a rule-based report when MedGemma is unavailable.
8. Use either the Streamlit dashboard or CLI pipeline.

This is a decision-support demo, not a diagnostic system.

## Dataset

The original work used the VinBigData chest X-ray dataset:

| Item | Value |
| --- | --- |
| Dataset | VinBigData chest X-ray annotations |
| Images | 15,000 |
| Annotation format | YOLO with WBF (Weighted Box Fusion) |
| Original split | 11,250 train / 3,000 validation / 750 test |
| Classes | 15 |

Classes:

`Aortic enlargement`, `Atelectasis`, `Calcification`, `Cardiomegaly`, `Consolidation`, `ILD`, `Infiltration`, `Lung Opacity`, `Nodule/Mass`, `Other lesion`, `Pleural Effusion`, `Pleural thickening`, `Pneumothorax`, `Pulmonary fibrosis`, `No finding`.

## Training Results

Metrics below are extracted from `notebooks/MEDICALCAPTIONING_FINAL.ipynb` and the YOLO run artifacts in `docs/training_artifacts/`.

| Run | Data | Test images | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv8s 10 epochs | 5,000-image subset | 500 | 0.357 | 0.282 | 0.261 | Not reported in summary |
| YOLOv8m 50 epochs | 5,000-image subset | 500 | 0.423 | 0.346 | 0.334 | 0.195 |
| YOLOv8m V2 50 epochs | 7,500-image subset | 750 | 0.409 | 0.411 | 0.369 | 0.211 |

The final selected local model is the V2 YOLOv8m run:

```text
vinbigdata_yolov8m_7500_50ep/weights/best.pt
```

Training configuration highlights from `args.yaml`:

| Setting | Value |
| --- | --- |
| Base model | `/content/best_50ep.pt` |
| Epochs | 50 |
| Image size | 640 |
| Batch size | 8 |
| Optimizer | AdamW |
| Learning rate | 0.0005 |
| Augmentation | flip, mosaic, mixup, degrees |
| Hardware in notebook | Google Colab Tesla T4 |

## Architecture

```text
Chest X-ray image
  -> YOLO chest X-ray detector
  -> detection parsing
  -> confidence and priority classification
  -> annotated visualization
  -> structured prompt
  -> MedGemma or rule-based report
  -> report and metadata outputs
```

Future modality folders are included:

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

Only `chest_xray_detector.py` is implemented. The bone X-ray and brain MRI detectors are documented placeholders.

## Dashboard Preview

Training curves and validation prediction examples are stored in:

```text
docs/screenshots/
docs/training_artifacts/
```

![Training curves](docs/screenshots/training_curves.png)

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

For MedGemma access, create `.env` from `.env.example` and set:

```text
HF_TOKEN=your_token_here
```

The app works without this token by using the rule-based report generator.

## Usage

Run the Streamlit app:

```bash
streamlit run app/dashboard.py
```

Run CLI inference:

```bash
python -m app.inference --image path/to/image.png
```

Force the fallback report generator:

```bash
python -m app.inference --image path/to/image.png --no-medgemma
```

Outputs are written to:

```text
results/annotated/
results/reports/
```

## Model Weights

The trained YOLO weights are expected at:

```text
models/chest_xray/best.pt
```

The local repository was initialized with `best.pt` copied from the provided VinBigData V2 run. The weight file is ignored by Git and excluded from Docker images. For a GitHub release, upload weights as a release asset or provide a secure download link.

## Security

- No hardcoded tokens.
- Hugging Face access is loaded with `os.getenv("HF_TOKEN")`.
- `.env` files are ignored.
- Model weights and raw data are not committed.

## Limitations

- Not clinically validated.
- VinBigData is a chest X-ray object detection dataset; the model does not reason over full clinical context.
- Rare classes remain difficult, especially pneumothorax and atelectasis.
- The model can produce false positives and false negatives.
- MedGemma may be unavailable due to missing token, gated access, memory limits, or dependency issues.
- Reports must never be used without radiologist confirmation.

## Future Improvements

- Add calibrated confidence estimation.
- Add DICOM support and preprocessing.
- Add bone X-ray and brain MRI detectors.
- Add model registry and release-asset download.
- Add evaluation reports by class and threshold.
- Add generated report QA with clinician-authored rubrics.

## Tests

```bash
pytest
```

