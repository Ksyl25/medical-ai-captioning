"""Application configuration and clinical label metadata."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
ANNOTATED_DIR = RESULTS_DIR / "annotated"
REPORTS_DIR = RESULTS_DIR / "reports"

DEFAULT_CHEST_XRAY_WEIGHTS = MODELS_DIR / "chest_xray" / "best.pt"
HF_TOKEN_ENV = "HF_TOKEN"
MEDGEMMA_MODEL_ID = os.getenv("MEDGEMMA_MODEL_ID", "google/medgemma-4b-it")

CONFIDENCE_HIGH = 0.70
CONFIDENCE_MEDIUM = 0.45

CLASS_NAMES = [
    "Aortic enlargement",
    "Atelectasis",
    "Calcification",
    "Cardiomegaly",
    "Consolidation",
    "ILD",
    "Infiltration",
    "Lung Opacity",
    "Nodule/Mass",
    "Other lesion",
    "Pleural Effusion",
    "Pleural thickening",
    "Pneumothorax",
    "Pulmonary fibrosis",
    "No finding",
]

CLASS_DESCRIPTIONS = {
    "Aortic enlargement": "Possible enlargement of the thoracic aorta.",
    "Atelectasis": "Possible partial collapse or volume loss of lung tissue.",
    "Calcification": "Possible calcified focus.",
    "Cardiomegaly": "Possible enlarged cardiac silhouette.",
    "Consolidation": "Possible airspace consolidation.",
    "ILD": "Possible interstitial lung disease pattern.",
    "Infiltration": "Possible pulmonary infiltrate.",
    "Lung Opacity": "Possible abnormal lung opacity.",
    "Nodule/Mass": "Possible pulmonary nodule or mass.",
    "Other lesion": "Possible lesion outside the primary classes.",
    "Pleural Effusion": "Possible pleural fluid.",
    "Pleural thickening": "Possible pleural thickening.",
    "Pneumothorax": "Possible pleural air.",
    "Pulmonary fibrosis": "Possible fibrotic lung change.",
    "No finding": "No localized finding detected by the model.",
}

URGENT_FINDINGS = {"Pneumothorax", "Pleural Effusion"}
HIGH_CONFIDENCE_URGENT_FINDINGS = {"Cardiomegaly"}

