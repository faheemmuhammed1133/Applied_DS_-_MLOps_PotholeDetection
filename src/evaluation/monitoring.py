"""Lightweight feature-drift monitoring against the training reference table."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from src.features.feature_engineering import normalize_metadata
from src.storage import list_predictions


MONITORED_FEATURES = [
    "pothole_count", "total_area_fraction", "largest_area_fraction", "severity_norm",
    "traffic_risk", "weather_risk", "infrastructure_risk",
]


def drift_report(reference_csv: Path = Path("dataset/processed/priority_features.csv"),
                 min_predictions: int = 20) -> dict[str, Any]:
    if not reference_csv.exists():
        return {"status": "reference_missing", "reference": str(reference_csv), "features": {}}
    reference = pd.read_csv(reference_csv)
    reference = reference[reference["pothole_count"] > 0]
    current_rows = list_predictions(limit=1000)
    current_values: dict[str, list[float]] = {name: [] for name in MONITORED_FEATURES}
    for row in current_rows:
        if row["detection_count"] <= 0:
            continue
        features = row["features"]
        metadata = row["metadata"]
        current_values["pothole_count"].append(float(features.get("pothole_count", 0)))
        current_values["total_area_fraction"].append(float(features.get("total_area_fraction", 0)))
        current_values["largest_area_fraction"].append(float(features.get("largest_area_fraction", 0)))
        current_values["severity_norm"].append(float(features.get("severity_norm", 0)))
        if all(key in metadata for key in ("traffic_vehicles_day", "annual_rainfall_mm", "road_age_years")):
            normalized = normalize_metadata(metadata["traffic_vehicles_day"],
                                            metadata["annual_rainfall_mm"], metadata["road_age_years"])
            current_values["traffic_risk"].append(normalized["traffic_risk"])
            current_values["weather_risk"].append(normalized["weather_risk"])
            current_values["infrastructure_risk"].append(normalized["infrastructure_risk"])

    total_current = sum(bool(values) for values in current_values.values())
    if len([row for row in current_rows if row["detection_count"] > 0]) < min_predictions:
        return {"status": "insufficient_predictions", "minimum_required": min_predictions,
                "positive_predictions": len([row for row in current_rows if row["detection_count"] > 0]),
                "features": {}}

    output: dict[str, Any] = {}
    for feature in MONITORED_FEATURES:
        current = np.asarray(current_values[feature], dtype=float)
        baseline = reference[feature].dropna().to_numpy(dtype=float)
        if len(current) == 0 or len(baseline) == 0:
            continue
        scale = float(np.quantile(baseline, 0.95) - np.quantile(baseline, 0.05))
        distance = float(wasserstein_distance(baseline, current))
        normalized_distance = distance / scale if scale > 1e-12 else distance
        output[feature] = {
            "normalized_wasserstein": normalized_distance,
            "reference_mean": float(np.mean(baseline)),
            "current_mean": float(np.mean(current)),
            "flag": bool(normalized_distance >= 0.2),
        }
    return {
        "status": "ok",
        "reference_rows": int(len(reference)),
        "positive_predictions": int(len([row for row in current_rows if row["detection_count"] > 0])),
        "threshold": 0.2,
        "features": output,
        "interpretation": "Drift flags are investigation signals, not proof of model failure.",
    }
