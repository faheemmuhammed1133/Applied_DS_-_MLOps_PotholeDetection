# RoadGuard AI: technical evaluation report

## 1. Introduction and problem definition

RoadGuard AI is a small computer vision product prototype for identifying potholes and organizing follow-up work. Road inspection teams can receive many images from vehicle surveys, and a detector can reduce the manual effort needed to locate visible defects. Detection alone does not determine repair urgency. A confident box can describe a small defect on a quiet road, while lower-confidence or larger damage on a high-use route may deserve earlier inspection. The product therefore separates visual detection from a second prioritisation step that combines image features with road context.

The intended user flow is to upload a road image, review pothole boxes, enter traffic, rainfall, and road-age values, inspect the resulting score and explanation, and optionally record a human override. A dataset registry also makes it possible to explore the prepared RDD2022 India images. The prototype is an educational decision-support demonstration; its score is not a safety certification or a work order.

## 2. Data and preparation

The project uses only the labeled India training portion of RDD2022 available in the adjacent data folder. The sibling project’s code, models, and preprocessing outputs are not dependencies. The raw image and XML files are treated as read-only inputs. The source archive contained 7,706 JPEG images and 7,706 PASCAL VOC XML files. Every pair decoded successfully, and all images were 720 × 720 pixels. The annotations included 3,187 valid D40 boxes. The converter maps D40 to the single YOLO class `pothole`, ignores other damage classes, and keeps valid images without a D40 box as negative examples.

The converter writes copies of the prepared images and normalized YOLO text labels into this project. Copying the derived data makes the application independent of a mount to the neighboring directory and allows the Docker services to read the same dataset. A fixed seed and groups of contiguous filename IDs reduce the chance that nearby frames are distributed across splits. The resulting split contains 5,334 training, 1,572 validation, and 800 test images, with 2,238, 669, and 280 D40 boxes respectively. The split is approximately 69/20/10 because groups are kept together. The 500-ID grouping is a heuristic; the archive does not provide camera-session identifiers that would prove that every related frame remains together.

The source archive includes an unlabeled benchmark test directory. This project does not treat those images as labeled evaluation data. Its local test split is drawn from the labeled training portion. The inspection report, split manifest, and annotation contact sheet preserve the audit trail.

## 3. Feature engineering and priority targets

YOLO boxes provide count, total box-area fraction, largest and mean box-area fractions, and a visual severity value. Each area is divided by image area, so it describes a portion of the image rather than a physical pothole dimension. The severity component is `0.65 × min(total area fraction / 0.12, 1) + 0.35 × min(count / 5, 1)`. Road metadata is normalized using fixed reference scales: 2,000 vehicles per day, 300 mm annual rainfall, and 25 years of road age. Values above a scale are clipped to one.

RDD2022 does not provide per-image traffic, rainfall, or pavement age, nor does it provide repair outcomes. To make the pipeline reproducible, the project generates deterministic example values from the image ID and seed. These rows are explicitly marked `simulated`. They are for demonstrating joins, ranking, and feature pipelines; they must never be described as observed municipal data. The transparent target score is `100 × (0.35S + 0.30T + 0.20R + 0.15A)`, where S, T, R, and A are the normalized severity, traffic, rainfall, and age components. Scores map to Critical at 70 or above, Medium at 40–69.99, and Low below 40. An image with no D40 annotation is represented as “No pothole detected” and is excluded from priority-regression targets.

The feature table contains 7,706 images; 1,530 have at least one D40 annotation and are eligible for priority regression. Their grouped train, validation, and test portions contain 1,069, 317, and 144 positive images. The remaining 6,176 rows are valid negative images. The priority model receives ground-truth annotation features during training, then receives YOLO predictions at application time. This distinction is recorded because detector errors can change downstream scores.

## 4. Pothole detector

The detector is YOLO11n with a one-class head. The CPU-only PyTorch environment initially had no pretrained checkpoint. A checkpoint from the official Ultralytics assets release was downloaded as model initialization and fine-tuned on this project's RDD2022 India data; no extra road dataset was used. The recorded run trains for ten epochs at 320 pixels using 25% of the training images (1,334 images) to bound runtime on this CPU. The complete validation split is used during training; final metrics are measured on the held-out local test split. The artifact records training settings, a version ID, precision, recall, mAP@0.5, mAP@0.5:0.95, and measured sample FPS.

**Detection results from the trained run:**

| Measure | Result |
| --- | ---: |
| Precision | 0.229 |
| Recall | 0.111 |
| mAP@0.5 | 0.100 |
| mAP@0.5:0.95 | 0.0356 |
| Inference speed | 64.4 images/second (64-image sample, 320 px, CPU) |

These baseline results remain weak for deployment. They come from a partial-data, short fine-tune, so they should not be compared with longer full-data detector benchmarks as if the training setup were equivalent. The UI exposes a confidence threshold so reviewers can inspect the precision/recall trade-off, but it does not make the model operationally reliable.

## 5. Priority model and ranking evaluation

The priority comparison evaluates metadata-only, image-only, and combined feature sets. Random Forest is the consistent model for the ablation, while the combined feature set additionally compares Random Forest, Histogram Gradient Boosting, and XGBoost. The selection criterion is validation RMSE, and the selected combined model is evaluated once on the held-out priority test rows. The selected model is Histogram Gradient Boosting. On the synthetic test targets, it achieved RMSE 1.35 points, MAE 1.03 points, R² 0.993, NDCG@5 0.9992, and NDCG@10 0.9999.

| Feature set | Model | Validation RMSE | Test RMSE | Test NDCG@10 |
| --- | --- | ---: | ---: | ---: |
| Metadata only | Random Forest | 9.44 | 10.33 | 0.784 |
| Image only | Random Forest | 13.70 | 13.22 | 0.872 |
| Combined | Random Forest | 2.51 | 2.27 | 0.997 |
| Combined | Histogram Gradient Boosting | **1.46** | **1.35** | **0.9999** |
| Combined | XGBoost | 1.52 | 1.40 | 0.9994 |

The combined model ranked the generated labels more accurately than either modality alone; the full comparison table contains MAE, R², NDCG@5, and validation/test metrics for every row.

Those unusually high ranking scores are expected because the target labels are generated directly from the same visual and simulated metadata features. They measure how closely a model reproduces the illustrative formula. They do not show that the ranking agrees with engineers, predicts collisions, or improves maintenance outcomes. A future evaluation must gather independently assessed severity and repair-priority labels before claiming real-world priority accuracy.

## 6. Explainability and feature selection

The training report includes permutation importance on the held-out priority test set, SHAP mean absolute values, and a bar chart. Permutation rankings were recomputed with three seeds; the mean pairwise Spearman rank agreement was 1.0 in this run. Traffic exposure and visual severity had the strongest influence, followed by rainfall and road age. Total and mean box area were weaker in this synthetic target. The duplicate area-density field is retained in the feature table for inspection but excluded from the fitted feature set because it is identical to total box-area fraction. Local predictions return SHAP values when supported by the selected tree model and also show score-point contributions from the readable baseline formula.

Explainability describes how this model and formula produced a number. It cannot validate the weights or turn the synthetic context variables into measured facts. Feature importance may change after replacing simulated metadata and rule-generated targets with field data.

## 7. Application and human review

FastAPI accepts image uploads, validates image decoding and metadata completeness, runs the detector, computes features, and returns a score only when detections and all three metadata values are present. A no-detection image is reported as “No pothole detected,” not Low priority. SQLite stores prediction history, detection summaries, model version, user metadata, and human review fields. Reviewers can save an override, reason, name, and timestamp; these changes do not silently retrain or promote a model.

The Streamlit dashboard provides image upload and visualization, priority registry filters, prediction history, a review form, and model/monitoring summaries. The RDD2022 registry is intentionally labeled as annotation-reference data with simulated metadata. It is not presented as YOLO output. The registry sorts higher illustrative reference scores first and keeps no-pothole images distinct.

## 8. MLOps, monitoring, and deployment

MLflow records detector and priority experiment parameters and metrics in a local SQLite tracking store. Detector and priority artifacts are versioned under `models/versions/`, and a current model copy is used by the API. The GitHub Actions CI workflow installs project requirements and runs the unit/API test suite on pushes and pull requests. A tag-based CD workflow builds and publishes the container image to GHCR. Docker Compose starts the API and Streamlit dashboard with local mounts for the processed dataset, models, database, and reports.

Monitoring stores prediction distributions and compares recent positive-prediction features with the training reference using normalized Wasserstein distance. A flag at 0.2 prompts investigation. It is not an automatic failure decision, retraining trigger, or model replacement. The reviewer workflow provides an additional source of future labeled feedback, subject to a separate review and model-validation process.

## 9. Limitations and conclusion

The present detector is fine-tuned for ten epochs on a fraction of one country’s data, and its measured test mAP remains low. The weights need more training, threshold calibration, and external validation before operational use. The camera and weather distribution covers one dataset subset, and road metadata is entirely simulated. Box area does not measure depth, volume, or structural risk. Synthetic priority labels inherit the assumptions and thresholds of their formula, and near-perfect NDCG against them is not evidence of public safety.

The project demonstrates an end-to-end software path: VOC inspection, YOLO conversion, grouped data splitting, feature generation, two model pipelines, quantitative evaluation, explanations, persistence, a live API and interface, human review, drift summaries, experiment tracking, tests, and container deployment. The next scientifically meaningful step is to replace simulated metadata and formula targets with measured roadway context and blinded engineering reviews, then assess geographic generalization and detector quality on independently labeled data.
