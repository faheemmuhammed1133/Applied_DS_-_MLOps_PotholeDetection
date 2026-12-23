"""Shared prediction composition used by the API and integration tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.detection.predict import detect_array
from src.evaluation.explainability import local_shap_values
from src.features.feature_engineering import (
    baseline_contributions,
    baseline_priority_score,
    extract_detection_features,
    normalize_metadata,
    priority_category,
)
from src.prioritisation.predict import predict_priority


def predict_image(image, image_name: str, metadata: dict[str, float] | None,
                  detector: Any, priority_artifact: dict[str, Any],
                  confidence: float = 0.25, image_size: int = 640) -> dict[str, Any]:
    height, width = image.shape[:2]
    detections = detect_array(image, detector, confidence, image_size)
    visual = extract_detection_features(detections, width, height)
    result: dict[str, Any] = {
        "image_name": image_name,
        "image_width": width,
        "image_height": height,
        "detection_count": int(visual["pothole_count"]),
        "detections": detections,
        "features": visual,
        "metadata": metadata or {},
        "metadata_source": "user_supplied" if metadata else "missing",
        "confidence_threshold": confidence,
        "priority_score": None,
        "rule_baseline_score": None,
        "priority": "No pothole detected" if not detections else "Metadata required",
        "explanation": {},
        "model_version": priority_artifact.get("model_version", priority_artifact.get("model_name", "unknown")),
    }
    if not detections or metadata is None:
        return result

    normalized = normalize_metadata(
        metadata["traffic_vehicles_day"], metadata["annual_rainfall_mm"], metadata["road_age_years"]
    )
    model_features = {**visual, **normalized}
    score = predict_priority(model_features, priority_artifact)
    result["priority_score"] = score
    result["rule_baseline_score"] = baseline_priority_score(visual, normalized)
    result["priority"] = priority_category(score, visual["pothole_count"])
    explanation = {
        "baseline_component_points": baseline_contributions(visual, normalized),
        "baseline_formula": "100 * (0.35*visual severity + 0.30*traffic + 0.20*rainfall + 0.15*road age)",
        "metadata_is_simulated": False,
    }
    try:
        explanation["model_shap_values"] = local_shap_values(
            priority_artifact["model"], model_features, priority_artifact["feature_columns"]
        )
    except Exception as exc:
        explanation["model_shap_values"] = {}
        explanation["shap_status"] = f"unavailable: {type(exc).__name__}"
    result["explanation"] = explanation
    return result
