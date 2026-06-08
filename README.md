<div align="center">

# medical-ai-captioning

### Chest X-ray anomaly detection and AI-assisted medical report generation

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white">
  <img alt="YOLOv8" src="https://img.shields.io/badge/YOLOv8-111827?style=for-the-badge">
  <img alt="MedGemma-4B" src="https://img.shields.io/badge/MedGemma--4B-4285F4?style=for-the-badge">
  <img alt="HuggingFace Transformers" src="https://img.shields.io/badge/HuggingFace%20Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white">
</p>

<p>
  <img alt="Medical Imaging" src="https://img.shields.io/badge/Medical%20Imaging-0F766E?style=flat-square">
  <img alt="Chest X-Ray" src="https://img.shields.io/badge/Chest%20X--Ray-2563EB?style=flat-square">
  <img alt="Computer Vision" src="https://img.shields.io/badge/Computer%20Vision-7C3AED?style=flat-square">
  <img alt="Object Detection" src="https://img.shields.io/badge/Object%20Detection-EA580C?style=flat-square">
  <img alt="AI-Assisted Reporting" src="https://img.shields.io/badge/AI--Assisted%20Reporting-16A34A?style=flat-square">
</p>

</div>

---

## Overview

`medical-ai-captioning` is an end-to-end medical AI demo that turns a chest X-ray image into localized anomaly detections, confidence-aware visualizations, and a structured draft report. The detection stage uses a trained YOLOv8m model on VinBigData chest X-ray annotations, while the reporting stage can use MedGemma-4B through Hugging Face Transformers or automatically fall back to a rule-based generator.

The project addresses a practical medical imaging workflow: radiographic findings must be localized, confidence must be communicated clearly, and generated text must remain cautious. Instead of producing a black-box caption, this pipeline exposes every step from bounding boxes to clinical-priority labels to the final report.

> This repository is a portfolio and educational project. It is not clinically validated and must not be used for diagnosis or patient triage.

![Example YOLO prediction](docs/screenshots/example_prediction.jpg)

## Project Highlights

- YOLOv8m chest X-ray anomaly detection using VinBigData-derived training artifacts.
- Detection across 15 chest X-ray classes, including cardiomegaly, pneumothorax, pleural effusion, lung opacity, pulmonary fibrosis, and no finding.
- Confidence-based clinical prioritization with High, Medium, and Low confidence bands.
- Professional Streamlit dashboard for image upload, annotated visualization, findings table, MedGemma status, and report download.
- CLI inference pipeline for reproducible local analysis.
- MedGemma-assisted report generation with safe automatic fallback when `HF_TOKEN`, gated access, dependencies, or GPU memory are unavailable.
- Future-proof modality structure for chest X-ray, bone X-ray, and brain MRI detectors.

## Development Journey

The project evolved from a baseline object detector into a complete image-to-report workflow. Metrics below are extracted from `notebooks/MEDICALCAPTIONING_FINAL.ipynb` and the YOLO artifacts in `docs/training_artifacts/`.

### Phase 1: YOLOv8s Baseline

The first experiment validated the detection pipeline on a balanced 5,000-image subset. YOLOv8s was trained for 10 epochs to test data preparation, labels, augmentation, and evaluation flow.

| Phase | Model | Data | Epochs | Test Images | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | YOLOv8s | 5,000-image subset | 10 | 500 | 0.357 | 0.282 | 0.261 | Not reported |

### Phase 2: YOLOv8m Training

The next iteration moved to YOLOv8m for stronger feature extraction and trained for 50 epochs on the same 5,000-image subset.

| Phase | Model | Data | Epochs | Test Images | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Larger model | YOLOv8m | 5,000-image subset | 50 | 500 | 0.423 | 0.346 | 0.334 | 0.195 |

### Phase 3: Dataset Expansion

The final iteration expanded the dataset from 5,000 to 7,500 images, prioritizing rare classes such as pneumothorax, atelectasis, calcification, consolidation, and infiltration. Training resumed from the previous YOLOv8m weights with a reduced learning rate.

| Phase | Model | Data | Epochs | Test Images | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Final V2 | YOLOv8m | 7,500-image subset | 50 | 750 | 0.409 | 0.411 | 0.369 | 0.211 |

### Metric Progression

| Experiment | Precision | Recall | mAP50 | mAP50-95 | Main Outcome |
| --- | ---: | ---: | ---: | ---: | --- |
| YOLOv8s baseline | 0.357 | 0.282 | 0.261 | Not reported | Pipeline validated |
| YOLOv8m 50 epochs | 0.423 | 0.346 | 0.334 | 0.195 | Better detection quality |
| YOLOv8m V2 expanded data | 0.409 | 0.411 | 0.369 | 0.211 | Higher recall and mAP after dataset expansion |

## Technical Challenges

| Challenge | Engineering Decision |
| --- | --- |
| Strong class imbalance, with `No finding` dominating the dataset | Built balanced subsets and capped frequent classes to improve exposure to pathology labels. |
| Rare pathology detection for classes such as pneumothorax and atelectasis | Expanded the dataset from 5,000 to 7,500 images with rare-class prioritization. |
| Limited GPU memory on Google Colab Tesla T4 | Used sequential execution: run YOLO first, release GPU memory, then load MedGemma. |
| YOLO and MedGemma cannot comfortably run together on the same T4 session | The application treats report generation as optional and provides a rule-based fallback. |
| Medical reports must not overstate certainty | Prompt and fallback report templates require cautious language and radiologist confirmation. |
| Portfolio usability without private tokens or high-end GPU | Streamlit and CLI remain usable without MedGemma by defaulting to the rule-based generator. |

## Dataset

The original work used the VinBigData chest X-ray dataset.

| Item | Value |
| --- | --- |
| Dataset | VinBigData chest X-ray annotations |
| Images | 15,000 |
| Annotation format | YOLO with WBF, Weighted Box Fusion |
| Original split | 11,250 train / 3,000 validation / 750 test |
| Classes | 15 |

Classes:

`Aortic enlargement`, `Atelectasis`, `Calcification`, `Cardiomegaly`, `Consolidation`, `ILD`, `Infiltration`, `Lung Opacity`, `Nodule/Mass`, `Other lesion`, `Pleural Effusion`, `Pleural thickening`, `Pneumothorax`, `Pulmonary fibrosis`, `No finding`.

## Training Results

### Final Test Metrics

| Run | Data | Test Images | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv8s 10 epochs | 5,000-image subset | 500 | 0.357 | 0.282 | 0.261 | Not reported |
| YOLOv8m 50 epochs | 5,000-image subset | 500 | 0.423 | 0.346 | 0.334 | 0.195 |
| YOLOv8m V2 50 epochs | 7,500-image subset | 750 | 0.409 | 0.411 | 0.369 | 0.211 |

### Final V2 Per-Class Results

| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 750 | 2199 | 0.409 | 0.411 | 0.369 | 0.211 |
| Aortic enlargement | 192 | 214 | 0.628 | 0.874 | 0.839 | 0.507 |
| Atelectasis | 20 | 25 | 0.390 | 0.129 | 0.207 | 0.0619 |
| Calcification | 47 | 75 | 0.309 | 0.320 | 0.205 | 0.0727 |
| Cardiomegaly | 151 | 161 | 0.785 | 0.876 | 0.889 | 0.577 |
| Consolidation | 34 | 39 | 0.342 | 0.282 | 0.300 | 0.122 |
| ILD | 25 | 51 | 0.228 | 0.333 | 0.237 | 0.0894 |
| Infiltration | 60 | 104 | 0.368 | 0.288 | 0.288 | 0.112 |
| Lung Opacity | 110 | 164 | 0.347 | 0.341 | 0.281 | 0.101 |
| Nodule/Mass | 67 | 130 | 0.276 | 0.300 | 0.215 | 0.0916 |
| Other lesion | 88 | 151 | 0.235 | 0.166 | 0.100 | 0.0351 |
| Pleural Effusion | 69 | 121 | 0.384 | 0.413 | 0.357 | 0.154 |
| Pleural thickening | 122 | 223 | 0.309 | 0.224 | 0.186 | 0.0668 |
| Pneumothorax | 8 | 12 | 0.188 | 0.333 | 0.162 | 0.0757 |
| Pulmonary fibrosis | 118 | 279 | 0.405 | 0.294 | 0.273 | 0.110 |
| No finding | 450 | 450 | 0.937 | 0.996 | 0.991 | 0.991 |

### Training Artifacts

The following visual artifacts are reused from the final YOLOv8m V2 run.

| Training Curves | Confusion Matrix |
| --- | --- |
| ![Training curves](docs/training_artifacts/results.png) | ![Confusion matrix](docs/training_artifacts/confusion_matrix.png) |

| Precision-Recall Curve | F1 Curve |
| --- | --- |
| ![Precision-recall curve](docs/training_artifacts/BoxPR_curve.png) | ![F1 curve](docs/training_artifacts/BoxF1_curve.png) |

## Architecture

```mermaid
flowchart TD
    A["Chest X-ray"] --> B["YOLOv8m Detection"]
    B --> C["Confidence Analysis"]
    C --> D["Annotated Image"]
    D --> E["Prompt Generation"]
    E --> F["MedGemma / Rule-Based Generator"]
    F --> G["Structured Medical Report"]
```

| Component | Role |
| --- | --- |
| `app/detectors/chest_xray_detector.py` | Loads the YOLO weights and parses predictions into structured detections. |
| `app/visualization.py` | Draws confidence-colored bounding boxes and saves annotated images. |
| `app/prompt_builder.py` | Builds a cautious prompt containing findings, confidence, priority, and bounding boxes. |
| `app/report_generator.py` | Attempts MedGemma generation and falls back to deterministic rule-based reporting. |
| `app/inference.py` | Runs the full CLI pipeline from image to report. |
| `app/dashboard.py` | Provides the Streamlit upload and review interface. |

Future modality folders are already included:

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

Only the chest X-ray detector is implemented. Bone X-ray and brain MRI are documented placeholders for future extension.

## Dashboard Preview

### Validation Prediction Example

![Example YOLO prediction](docs/screenshots/example_prediction.jpg)

This image shows a reused validation prediction grid from the final YOLO run. It demonstrates the object detection stage: chest X-ray regions are localized with predicted class labels and bounding boxes before any report text is generated.

### Training Curves

![Training curves](docs/screenshots/training_curves.png)

This artifact summarizes the final training run behavior across losses and validation metrics. It supports the model development story and links the deployed demo back to the actual training outputs.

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

- The project is not clinically validated.
- The model was trained on VinBigData chest X-rays and may not generalize to other hospitals, devices, populations, or imaging protocols.
- Class imbalance remains a major limitation, especially for rare pathologies such as pneumothorax and atelectasis.
- Confidence scores are useful for communication but are not calibrated clinical probabilities.
- Bounding boxes indicate possible localized findings; they do not establish a diagnosis.
- MedGemma-generated text requires expert review and can reflect errors from the detector.
- The demo is educational and portfolio-focused, not a medical device.

## Future Improvements

- Train and evaluate on the full dataset with stronger rare-class sampling.
- Add DICOM input support and medical image preprocessing.
- Export YOLO weights to ONNX for faster deployment.
- Add a FastAPI backend for production-style inference serving.
- Add multi-modality detectors for bone X-ray and brain MRI.
- Improve explainability with confidence calibration and threshold analysis.
- Add report-quality evaluation with clinician-authored rubrics.
- Add release-based model weight downloads instead of local-only weights.

## Tests

```bash
pytest
```

