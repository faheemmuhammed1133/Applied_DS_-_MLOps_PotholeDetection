"""Build image and simulated road-metadata features for prioritisation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import random
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

IMAGE_FEATURES = [
    "pothole_count", "total_area_fraction", "largest_area_fraction",
    "mean_area_fraction", "severity_norm",
]
VISUAL_TABLE_FEATURES = [*IMAGE_FEATURES, "area_density"]
METADATA_FEATURES = ["traffic_risk", "weather_risk", "infrastructure_risk"]
COMBINED_FEATURES = IMAGE_FEATURES + METADATA_FEATURES
METADATA_LIMITS = {"traffic_vehicles_day": 2000.0, "annual_rainfall_mm": 300.0, "road_age_years": 25.0}


def _clip_unit(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def extract_detection_features(detections: Iterable[dict[str, Any]], width: int,
                               height: int) -> dict[str, float]:
    """Summarize YOLO boxes; area is a visual proxy, not physical size."""
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive.")
    areas: list[float] = []
    confidences: list[float] = []
    for detection in detections:
        x1, y1, x2, y2 = map(float, detection["box"])
        x1, x2 = sorted((min(max(x1, 0.0), width), min(max(x2, 0.0), width)))
        y1, y2 = sorted((min(max(y1, 0.0), height), min(max(y2, 0.0), height)))
        areas.append(max(0.0, (x2 - x1) * (y2 - y1) / (width * height)))
        if detection.get("confidence") is not None:
            confidences.append(float(detection["confidence"]))
    total = sum(areas)
    count = len(areas)
    largest = max(areas, default=0.0)
    mean = total / count if count else 0.0
    area_component = _clip_unit(total / 0.12)
    count_component = _clip_unit(count / 5.0)
    return {
        "pothole_count": float(count),
        "total_area_fraction": float(total),
        "largest_area_fraction": float(largest),
        "mean_area_fraction": float(mean),
        "area_density": float(total),
        "average_confidence": float(np.mean(confidences)) if confidences else 0.0,
        "maximum_confidence": float(max(confidences, default=0.0)),
        "severity_norm": 0.65 * area_component + 0.35 * count_component,
    }


def normalize_metadata(traffic_vehicles_day: float, annual_rainfall_mm: float,
                       road_age_years: float) -> dict[str, float]:
    values = {
        "traffic_vehicles_day": traffic_vehicles_day,
        "annual_rainfall_mm": annual_rainfall_mm,
        "road_age_years": road_age_years,
    }
    normalized: dict[str, float] = {}
    for key, value in values.items():
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be a finite non-negative number.")
        risk_name = {"traffic_vehicles_day": "traffic_risk", "annual_rainfall_mm": "weather_risk",
                     "road_age_years": "infrastructure_risk"}[key]
        normalized[risk_name] = _clip_unit(value / METADATA_LIMITS[key])
    return normalized


def priority_category(score: float | None, pothole_count: float) -> str:
    if pothole_count <= 0 or score is None:
        return "No pothole detected"
    if score >= 70:
        return "Critical"
    if score >= 40:
        return "Medium"
    return "Low"


def baseline_priority_score(image_features: dict[str, float], metadata: dict[str, float]) -> float | None:
    if image_features["pothole_count"] <= 0:
        return None
    score = 100.0 * (
        0.35 * image_features["severity_norm"]
        + 0.30 * metadata["traffic_risk"]
        + 0.20 * metadata["weather_risk"]
        + 0.15 * metadata["infrastructure_risk"]
    )
    return float(min(100.0, max(0.0, score)))


def baseline_contributions(image_features: dict[str, float], metadata: dict[str, float]) -> dict[str, float]:
    """Return transparent score-point contributions from the illustrative formula."""
    if image_features["pothole_count"] <= 0:
        return {}
    return {
        "Visual severity": 35.0 * image_features["severity_norm"],
        "Traffic exposure": 30.0 * metadata["traffic_risk"],
        "Rainfall exposure": 20.0 * metadata["weather_risk"],
        "Road age": 15.0 * metadata["infrastructure_risk"],
    }


def simulated_metadata(image_id: str, seed: int = 42) -> dict[str, float]:
    """Generate stable illustrative metadata; values are never real measurements."""
    key = hashlib.blake2b(f"{seed}:{image_id}".encode("utf-8"), digest_size=8).digest()
    rng = random.Random(int.from_bytes(key, "big"))
    return {
        "traffic_vehicles_day": round(rng.uniform(100, 3000), 1),
        "annual_rainfall_mm": round(rng.uniform(0, 320), 1),
        "road_age_years": round(rng.uniform(0.5, 30), 1),
        "metadata_source": "simulated",
    }


def _read_yolo_boxes(label_path: Path, width: int, height: int) -> list[dict[str, float]]:
    boxes: list[dict[str, float]] = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        class_id, cx, cy, bw, bh = map(float, parts)
        if int(class_id) != 0 or bw <= 0 or bh <= 0:
            continue
        x1 = (cx - bw / 2) * width
        y1 = (cy - bh / 2) * height
        x2 = (cx + bw / 2) * width
        y2 = (cy + bh / 2) * height
        boxes.append({"box": (x1, y1, x2, y2), "confidence": 1.0})
    return boxes


def build_training_table(dataset_root: Path, output_csv: Path, seed: int = 42,
                        metadata_csv: Path = Path("dataset/metadata/road_metadata.csv")) -> dict[str, Any]:
    """Create a row per labeled RDD image with GT visual features and simulated context."""
    rows: list[dict[str, Any]] = []
    for split in ("train", "val", "test"):
        image_dir = dataset_root / "images" / split
        label_dir = dataset_root / "labels" / split
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(f"Expected YOLO split folders under {dataset_root}: {split}")
        for image_path in sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}):
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            height, width = image.shape[:2]
            label_path = label_dir / f"{image_path.stem}.txt"
            visual = extract_detection_features(_read_yolo_boxes(label_path, width, height), width, height)
            raw_metadata = simulated_metadata(image_path.stem, seed)
            normalized = normalize_metadata(raw_metadata["traffic_vehicles_day"],
                                            raw_metadata["annual_rainfall_mm"],
                                            raw_metadata["road_age_years"])
            score = baseline_priority_score(visual, normalized)
            try:
                display_image_path = image_path.absolute().relative_to(Path.cwd()).as_posix()
            except ValueError:
                display_image_path = str(image_path.absolute())
            rows.append({
                "image_id": image_path.stem,
                "image_path": display_image_path,
                "split": split,
                **{name: visual[name] for name in VISUAL_TABLE_FEATURES},
                "average_confidence": visual["average_confidence"],
                "maximum_confidence": visual["maximum_confidence"],
                "traffic_vehicles_day": raw_metadata["traffic_vehicles_day"],
                "annual_rainfall_mm": raw_metadata["annual_rainfall_mm"],
                "road_age_years": raw_metadata["road_age_years"],
                **normalized,
                "priority_score": score,
                "priority": priority_category(score, visual["pothole_count"]),
                "metadata_source": "simulated",
                "visual_feature_source": "RDD2022 ground-truth annotation",
            })
    if not rows:
        raise ValueError("No usable images found in the prepared YOLO dataset.")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata_csv.parent.mkdir(parents=True, exist_ok=True)
    metadata_fields = ["image_id", "traffic_vehicles_day", "annual_rainfall_mm", "road_age_years", "metadata_source"]
    with metadata_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=metadata_fields)
        writer.writeheader()
        writer.writerows([{field: row[field] for field in metadata_fields} for row in rows])
    return {
        "rows": len(rows),
        "positive_rows": sum(row["pothole_count"] > 0 for row in rows),
        "negative_rows": sum(row["pothole_count"] == 0 for row in rows),
        "output": str(output_csv),
        "metadata_output": str(metadata_csv),
        "metadata_source": "simulated; deterministic by image ID and seed",
        "label_source": "illustrative weighted baseline, not reviewed repair outcomes",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset/processed/rdd2022_india"))
    parser.add_argument("--output", type=Path, default=Path("dataset/processed/priority_features.csv"))
    parser.add_argument("--metadata-output", type=Path, default=Path("dataset/metadata/road_metadata.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    import json
    print(json.dumps(build_training_table(args.dataset, args.output, args.seed, args.metadata_output), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
