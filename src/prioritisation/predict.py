"""Load and call the trained priority regressor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd


def load_priority_model(path: str | Path = "models/priority_model.pkl") -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Priority model not found: {path}. Run src.prioritisation.train first.")
    return joblib.load(path)


def predict_priority(features: dict[str, float], artifact: dict[str, Any] | None = None,
                     model_path: str | Path = "models/priority_model.pkl") -> float:
    artifact = artifact or load_priority_model(model_path)
    columns = artifact["feature_columns"]
    row = pd.DataFrame([{name: float(features[name]) for name in columns}], columns=columns)
    score = float(artifact["model"].predict(row)[0])
    return min(100.0, max(0.0, score))
