"""Global feature importance and local feature contribution helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance


def save_importance(model: Any, x_test: pd.DataFrame, y_test: pd.Series,
                    output_csv: Path, output_png: Path, seed: int = 42) -> dict[str, Any]:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    results = [permutation_importance(model, x_test, y_test, n_repeats=5,
                                      random_state=seed + offset, scoring="neg_root_mean_squared_error", n_jobs=1)
               for offset in range(3)]
    importances = np.stack([item.importances for item in results])
    importance = pd.DataFrame({
        "feature": x_test.columns,
        "permutation_importance_mean": importances.mean(axis=(0, 2)),
        "permutation_importance_std": importances.transpose(1, 0, 2).reshape(importances.shape[1], -1).std(axis=1),
    }).sort_values("permutation_importance_mean", ascending=False)
    ranks = [pd.Series(result.importances_mean, index=x_test.columns).rank(ascending=False).to_numpy() for result in results]
    correlations = []
    for i in range(len(ranks)):
        for j in range(i + 1, len(ranks)):
            value = float(spearmanr(ranks[i], ranks[j]).statistic)
            correlations.append(value if np.isfinite(value) else 1.0)
    stability = float(np.mean(correlations)) if correlations else 1.0
    importance["rank_stability_spearman_mean"] = stability
    importance.to_csv(output_csv, index=False)

    explanation_status = "ok"
    try:
        sample = x_test.sample(min(100, len(x_test)), random_state=seed)
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(sample)
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[..., 0]
        shap_mean = np.mean(np.abs(values), axis=0).reshape(-1)
        shap_table = pd.DataFrame({"feature": sample.columns, "mean_abs_shap": shap_mean})
        importance = importance.merge(shap_table, on="feature", how="left")
        importance.to_csv(output_csv, index=False)
    except Exception as exc:  # Keep model training usable across SHAP/tree API versions.
        explanation_status = f"unavailable: {type(exc).__name__}: {exc}"

    plot_data = importance.sort_values("permutation_importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(8, max(3.5, len(plot_data) * 0.38)))
    ax.barh(plot_data["feature"], plot_data["permutation_importance_mean"], color="#247A72")
    ax.set_xlabel("Increase in RMSE after shuffling")
    ax.set_title("Priority model permutation importance")
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=160)
    plt.close(fig)
    return {"permutation_importance": str(output_csv), "chart": str(output_png),
            "importance_rank_stability_spearman": stability, "shap_status": explanation_status}


def local_shap_values(model: Any, features: dict[str, float], columns: list[str]) -> dict[str, float]:
    row = pd.DataFrame([{name: float(features[name]) for name in columns}], columns=columns)
    explainer = shap.TreeExplainer(model)
    values = np.asarray(explainer.shap_values(row))
    if values.ndim == 3:
        values = values[..., 0]
    return {name: float(value) for name, value in zip(columns, values.reshape(-1))}
