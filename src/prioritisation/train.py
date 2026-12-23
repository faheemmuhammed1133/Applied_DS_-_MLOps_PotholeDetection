"""Train, compare, evaluate, and log the repair-priority regression models."""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from src.evaluation.explainability import save_importance
from src.evaluation.ranking_metrics import ndcg_at_k
from src.features.feature_engineering import COMBINED_FEATURES, IMAGE_FEATURES, METADATA_FEATURES


def _models(seed: int) -> dict[str, Any]:
    return {
        "random_forest": RandomForestRegressor(n_estimators=160, min_samples_leaf=2,
                                                max_features=0.9, random_state=seed, n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingRegressor(max_iter=180, learning_rate=0.08,
                                                                  max_leaf_nodes=20, random_state=seed),
        "xgboost": XGBRegressor(n_estimators=180, max_depth=5, learning_rate=0.06,
                                subsample=0.9, colsample_bytree=0.9, reg_lambda=2,
                                objective="reg:squarederror", random_state=seed, n_jobs=2,
                                verbosity=0),
    }


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "ndcg_at_5": ndcg_at_k(y_true, y_pred, 5),
        "ndcg_at_10": ndcg_at_k(y_true, y_pred, 10),
    }


def train_priority_model(feature_csv: Path, model_dir: Path = Path("models"),
                         report_dir: Path = Path("reports"), seed: int = 42) -> dict[str, Any]:
    frame = pd.read_csv(feature_csv)
    frame = frame.loc[frame["pothole_count"] > 0].copy()
    frame = frame.dropna(subset=["priority_score"])
    if frame.empty or set(frame["split"].unique()) < {"train", "val", "test"}:
        raise ValueError("Priority training requires positive examples in train, val, and test splits.")
    train = frame[frame["split"] == "train"]
    val = frame[frame["split"] == "val"]
    test = frame[frame["split"] == "test"]
    if min(len(train), len(val), len(test)) < 2:
        raise ValueError("Each priority split must contain at least two pothole images.")

    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    comparisons: list[dict[str, Any]] = []
    candidates: list[tuple[float, str, list[str], Any]] = []
    model_sets = {
        "metadata_only": METADATA_FEATURES,
        "image_only": IMAGE_FEATURES,
        "combined": COMBINED_FEATURES,
    }
    for set_name, columns in model_sets.items():
        algorithms = _models(seed) if set_name == "combined" else {"random_forest": _models(seed)["random_forest"]}
        for algo_name, model in algorithms.items():
            model.fit(train[columns], train["priority_score"])
            val_pred = np.clip(model.predict(val[columns]), 0, 100)
            val_metrics = _metrics(val["priority_score"].to_numpy(), val_pred)
            test_pred = np.clip(model.predict(test[columns]), 0, 100)
            test_metrics = _metrics(test["priority_score"].to_numpy(), test_pred)
            row = {"feature_set": set_name, "model": algo_name, **{f"val_{k}": v for k, v in val_metrics.items()},
                   **{f"test_{k}": v for k, v in test_metrics.items()}}
            comparisons.append(row)
            if set_name == "combined":
                candidates.append((val_metrics["rmse"], algo_name, columns, model))

    comparisons_frame = pd.DataFrame(comparisons).sort_values(["feature_set", "val_rmse"])
    comparisons_path = report_dir / "model_comparison.csv"
    comparisons_frame.to_csv(comparisons_path, index=False)
    _, selected_name, columns, selected_model = min(candidates, key=lambda item: item[0])
    y_test = test["priority_score"].to_numpy()
    pred_test = np.clip(selected_model.predict(test[columns]), 0, 100)
    final_metrics = _metrics(y_test, pred_test)

    artifact = {
        "model": selected_model,
        "feature_columns": list(columns),
        "model_name": selected_name,
        "model_version": f"priority-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "seed": seed,
        "training_rows": len(train),
        "metadata_source": "simulated",
        "label_source": "illustrative weighted baseline; not engineering-reviewed outcomes",
    }
    model_path = model_dir / "priority_model.pkl"
    joblib.dump(artifact, model_path)
    version_dir = model_dir / "versions" / artifact["model_version"]
    version_dir.mkdir(parents=True, exist_ok=True)
    versioned_model_path = version_dir / "priority_model.pkl"
    joblib.dump(artifact, versioned_model_path)
    metadata = {key: value for key, value in artifact.items() if key != "model"}
    metadata.update({"metrics": final_metrics, "validation_best_model": selected_name})
    metadata_path = model_dir / "priority_model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    importance_report = save_importance(
        selected_model, test[columns], test["priority_score"],
        report_dir / "feature_importance.csv", report_dir / "feature_importance.png", seed
    )
    metrics = {
        "selected_model": selected_name,
        "selected_feature_set": "combined",
        "train_positive_images": len(train),
        "validation_positive_images": len(val),
        "test_positive_images": len(test),
        "metrics": final_metrics,
        "feature_explanation": importance_report,
        "model_path": str(model_path),
        "model_metadata": str(metadata_path),
        "versioned_model": str(versioned_model_path),
        "comparison_table": str(comparisons_path),
        "target_caveat": "Metrics measure agreement with synthetic baseline scores, not actual repair outcomes.",
    }
    metrics_path = report_dir / "priority_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    tracking_uri = f"sqlite:///{Path('database/mlflow.db').resolve()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("RoadGuard-AI-Priority")
    with mlflow.start_run(run_name=f"priority-{selected_name}"):
        mlflow.log_params({"selected_model": selected_name, "features": ",".join(columns),
                           "seed": seed, "label_source": "synthetic_baseline"})
        mlflow.log_metrics(final_metrics)
        mlflow.log_artifact(str(comparisons_path))
        mlflow.log_artifact(str(metadata_path))
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("dataset/processed/priority_features.csv"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(train_priority_model(args.features, args.model_dir, args.report_dir, args.seed), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
