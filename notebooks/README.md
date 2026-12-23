# Reproducible analysis workflow

RoadGuard keeps the canonical analysis and training steps in importable Python modules so the same logic runs from notebooks, the API, and command-line jobs. The equivalent stages are:

1. Data exploration and annotation visualization — `python -m src.data.preprocessing inspect` and `visualize`.
2. Feature engineering and simulated metadata — `python -m src.features.feature_engineering`.
3. YOLO training — `python -m src.detection.train`.
4. Priority model comparison — `python -m src.prioritisation.train`.
5. Evaluation and monitoring — generated reports in `reports/` and `/metrics` plus `/monitoring/*` API routes.

This keeps notebook experiments from forking a separate preprocessing implementation. The generated report artifacts and model metadata contain the results for the reproducible run used in this repository.
