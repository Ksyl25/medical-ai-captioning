# Extracted Metrics

Source files:

- `notebooks/MEDICALCAPTIONING_FINAL.ipynb`
- `docs/training_artifacts/results.csv`
- `docs/training_artifacts/args.yaml`

## Final Notebook Test Evaluation

YOLOv8m V2 on 7,500-image subset:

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

## Training Run Final Row

The copied `results.csv` final epoch row reports validation/training-run metrics:

| Epoch | Precision | Recall | mAP50 | mAP50-95 |
| ---: | ---: | ---: | ---: | ---: |
| 50 | 0.43748 | 0.42416 | 0.39003 | 0.22297 |

