# Model Card

## Model

YOLOv8m object detector for chest X-ray anomaly localization.

## Intended Use

- Portfolio demonstration of medical AI engineering.
- Chest X-ray anomaly detection demo.
- Bounding box visualization and structured report drafting.
- Educational discussion of confidence and clinical priority.

## Not Intended Use

- Clinical diagnosis.
- Autonomous triage.
- Emergency decision-making.
- Replacement for radiologist interpretation.
- Use on modalities other than chest X-ray.

## Dataset

The original project used VinBigData chest X-ray annotations:

- 15,000 chest X-rays.
- YOLO-format annotations with WBF.
- 15 classes.
- Original split reported in the project report: 11,250 train, 3,000 validation, 750 test.

Final V2 training used an extended 7,500-image subset with rare-class prioritization.

## Classes

`Aortic enlargement`, `Atelectasis`, `Calcification`, `Cardiomegaly`, `Consolidation`, `ILD`, `Infiltration`, `Lung Opacity`, `Nodule/Mass`, `Other lesion`, `Pleural Effusion`, `Pleural thickening`, `Pneumothorax`, `Pulmonary fibrosis`, `No finding`.

## Metrics

Metrics extracted from the final notebook evaluation:

| Run | Test images | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv8m V1, 50 epochs | 500 | 0.423 | 0.346 | 0.334 | 0.195 |
| YOLOv8m V2, 50 epochs | 750 | 0.409 | 0.411 | 0.369 | 0.211 |

Final V2 per-class mAP50 examples:

| Class | mAP50 |
| --- | ---: |
| Aortic enlargement | 0.839 |
| Cardiomegaly | 0.889 |
| No finding | 0.991 |
| Pneumothorax | 0.162 |
| Atelectasis | 0.207 |

## Limitations

- Rare findings have weaker performance than frequent classes.
- The detector is trained on downscaled chest X-ray images and may not generalize to other institutions or devices.
- Bounding boxes do not equal clinical diagnosis.
- Confidence values are not calibrated probabilities.
- Reports are generated from detector outputs and can amplify detection errors.

## Ethical Considerations

- False negatives could delay care if used improperly.
- False positives could create unnecessary anxiety or follow-up.
- Dataset imbalance can affect fairness across pathologies and patient subgroups.
- Human clinical review is mandatory for any real-world use.

## Medical Disclaimer

This model and repository are for demonstration and education only. Outputs may be wrong and must be reviewed by a qualified radiologist. Do not use this project for diagnosis, treatment, or patient triage.

