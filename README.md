# RoadGuard AI

RoadGuard AI is a road damage detection and repair-prioritisation project. It keeps pothole detection separate from repair priority: a YOLO detector finds potholes, while a later scoring component combines image evidence with road metadata.

## Project data source

The pipeline audits the existing sibling dataset at `../MLOpsandAppliedDS/data/raw/RDD2022_India/India/train`, converts PASCAL VOC XML annotations to one-class YOLO labels (`D40` → `pothole`), makes deterministic train/validation/test splits, engineers image and metadata features, trains both models, and serves predictions through an API and dashboard. RDD2022 also includes road damage classes other than potholes; this detector intentionally keeps only `D40` boxes. Images with valid annotations but no `D40` box are retained as negative examples.

Only the sibling RDD2022 India image and XML files are used as road-damage data. No code, models, feature tables, or preprocessed output from that sibling project are used. The preparation step copies its labeled training images into this workspace; the original files remain read-only. The official dataset source is documented in the [RoadDamageDetector repository](https://github.com/sekilab/RoadDamageDetector). Do not put the sibling archive's unlabeled benchmark test set through the labeled-data split step.

### Python environment

This project uses the existing environment at `~/Desktop/AI_DS/.venv`; it does not create or modify an environment. The only sibling-project files used are the RDD2022 India image and XML data. No sibling code, model, pipeline, or preprocessed artifact is imported.

```bash
cd "$HOME/Desktop/AI_DS/Feature engineering appplied ds "
~/Desktop/AI_DS/.venv/bin/python -m pip install -r requirements.txt
```

### Audit the dataset

```bash
RDD_TRAIN=../MLOpsandAppliedDS/data/raw/RDD2022_India/India/train
~/Desktop/AI_DS/.venv/bin/python -m src.data.preprocessing inspect \
  --images "$RDD_TRAIN/images" \
  --annotations "$RDD_TRAIN/annotations/xmls" \
  --output dataset/processed/inspection.json
```

The audit reports paired and unpaired files, unreadable images, image dimensions, and annotation class counts. It does not change the source dataset.

### Visualize annotation samples

```bash
RDD_TRAIN=../MLOpsandAppliedDS/data/raw/RDD2022_India/India/train
~/Desktop/AI_DS/.venv/bin/python -m src.data.preprocessing visualize \
  --images "$RDD_TRAIN/images" \
  --annotations "$RDD_TRAIN/annotations/xmls" \
  --output reports/annotation_samples.jpg \
  --count 9
```

The contact sheet draws only D40 pothole boxes.

### Convert annotations and create splits

```bash
RDD_TRAIN=../MLOpsandAppliedDS/data/raw/RDD2022_India/India/train
~/Desktop/AI_DS/.venv/bin/python -m src.data.preprocessing prepare \
  --images "$RDD_TRAIN/images" \
  --annotations "$RDD_TRAIN/annotations/xmls" \
  --output dataset/processed/yolo \
  --seed 42 \
  --group-block-size 500
```

The converter writes `images/{train,val,test}`, matching `labels/{train,val,test}`, `data.yaml`, `split_manifest.csv`, and `preparation_report.json`. Splitting groups files by their parent directory and contiguous numeric filename blocks to reduce leakage between adjacent frames. The block size is a practical heuristic, not a substitute for capture-session IDs; review the source naming scheme and adjust it if session metadata is available. The report includes per-split class counts so a small or imbalanced dataset can be reviewed before training. By default the prepared image files are copied into this project so Docker can read them without mounting sibling directories.

The generated report and local dataset are reproducible for the same inputs and seed. Generated images and model weights stay outside Git because of their size; rebuild them from the sibling image/XML files when needed.

### Engineer features and generate metadata

```bash
~/Desktop/AI_DS/.venv/bin/python -m src.features.feature_engineering \
  --dataset dataset/processed/rdd2022_india \
  --output dataset/processed/priority_features.csv \
  --metadata-output dataset/metadata/road_metadata.csv \
  --seed 42
```

Image features come from the prepared D40 annotations for the priority-model training table. Traffic, annual rainfall, and road age are deterministic simulated values, clearly marked as such. The formula creates illustrative target scores; no engineering-reviewed repair labels exist in this dataset.

### Train and evaluate models

```bash
~/Desktop/AI_DS/.venv/bin/python -m src.detection.train \
  --data dataset/processed/rdd2022_india/data.yaml \
  --model-config models/yolo11n.pt \
  --epochs 10 --imgsz 320 --fraction 0.25 --device cpu

~/Desktop/AI_DS/.venv/bin/python -m src.prioritisation.train \
  --features dataset/processed/priority_features.csv
```

The detector fine-tunes YOLO11n from the [official Ultralytics model checkpoint](https://github.com/ultralytics/assets/releases/tag/v8.3.0) stored at `models/yolo11n.pt`; it uses only the RDD2022 India images as road-damage training data. The recorded run uses CPU, 320-pixel input, and a 25% training fraction to fit the available machine. Detector metrics include precision, recall, mAP@0.5, mAP@0.5:0.95, and measured sample FPS. Priority training compares metadata-only, image-only, and combined inputs and compares Random Forest, Histogram Gradient Boosting, and XGBoost on combined inputs. MLflow stores experiments in `database/mlflow.db`.

### Run API and dashboard

```bash
~/Desktop/AI_DS/.venv/bin/python -m uvicorn api.main:app --reload
```

In a second terminal:

```bash
~/Desktop/AI_DS/.venv/bin/streamlit run ui/app.py
```

The API is available at `http://localhost:8000` and its OpenAPI page at `http://localhost:8000/docs`; the dashboard opens at `http://localhost:8501`. Uploaded images can be scored with user-supplied metadata. Leaving all metadata blank still returns detections and explicitly reports that a priority is unavailable; partial metadata is rejected.

### Run tests and containers

```bash
~/Desktop/AI_DS/.venv/bin/python -m pytest -q
docker compose up --build
```

The container expects prepared data in `dataset/processed/` and trained weights in `models/`. GitHub Actions runs tests on pushes and pull requests; a version tag builds and publishes the Docker image to GHCR.

The project environment uses `requirements.txt` for training, explainability, experiment tracking, and tests. Docker uses `requirements-runtime.txt` for API and dashboard inference, with CPU-only PyTorch wheels; it omits the training-only XGBoost and MLflow packages.

## Project roadmap

1. Data audit and YOLO annotation preparation.
2. Image and simulated road-metadata feature engineering.
3. YOLO training and detection evaluation.
4. Transparent priority baseline, model comparison, ranking evaluation, and explainability.
5. FastAPI service, Streamlit dashboard, SQLite history, and human review.
6. MLflow experiment tracking, drift signals, Docker, CI/CD, and documentation.

Priority scores built from simulated traffic, rainfall, or road-age values must be labeled as illustrative. They are not engineering safety assessments until calibrated against reviewed field outcomes. NDCG measures ranking against this project's reference labels; it does not establish road-safety performance.

## Reports

- [RDD2022 data audit](reports/phase1_data_audit.md)
- [Evaluation report](reports/evaluation_report.md)
- [Sample D40 annotations](reports/annotation_samples.jpg)
- The training run writes `reports/detection_metrics.json`, `reports/priority_metrics.json`, `reports/model_comparison.csv`, `reports/feature_importance.csv`, and `reports/feature_importance.png`.

## Demonstration plan (10 minutes)

| Time | Show |
| --- | --- |
| 0–1 min | Road repair prioritisation and why detection is a separate task |
| 1–2 min | RDD2022 India audit, splits, and annotation contact sheet |
| 2–3 min | YOLO boxes and detector evaluation |
| 3–4 min | Image features, simulated metadata, and baseline formula |
| 4–5 min | Model comparison, RMSE, and NDCG caveat |
| 5–6 min | SHAP and permutation importance |
| 6–8 min | Upload image, add metadata, inspect priority registry |
| 8–9 min | Record a human review and view SQLite history |
| 9–10 min | Drift signals, limits, and next steps |

## Future extensions

Use municipal traffic counts, weather records, and road inventory instead of generated context. Add engineer-reviewed severity and repair outcomes for model calibration. Add GPS coordinates and a geospatial damage map, then consider camera surveys from maintenance vehicles after validating the detector across regions and conditions.

## Architecture

```mermaid
flowchart LR
  A[RDD2022 images + VOC XML] --> B[Audit and YOLO split]
  B --> C[YOLO11 pothole detector]
  B --> D[GT features + simulated metadata]
  D --> E[Priority model and baseline]
  C --> F[FastAPI prediction service]
  E --> F
  F --> G[SQLite prediction history and reviews]
  G --> H[Streamlit dashboard]
  E --> I[SHAP and permutation importance]
  C --> J[mAP, precision, recall, FPS]
  E --> K[RMSE, NDCG, feature drift]
  C -. experiments .-> L[MLflow]
  E -. experiments .-> L
```
