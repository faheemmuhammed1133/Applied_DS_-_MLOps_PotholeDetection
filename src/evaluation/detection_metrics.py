"""Normalize Ultralytics validation results into report-ready fields."""

from __future__ import annotations

from typing import Any


def detection_metrics(result: Any) -> dict[str, float]:
    box = result.box
    return {
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
    }
