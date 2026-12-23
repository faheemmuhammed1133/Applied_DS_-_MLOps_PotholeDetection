"""YOLO inference helpers that return JSON-friendly detections."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from ultralytics import YOLO


def load_detector(weights: str | Path = "models/pothole_detector.pt") -> YOLO:
    path = Path(weights)
    if not path.exists():
        raise FileNotFoundError(f"Pothole detector not found: {path}. Run src.detection.train first.")
    return YOLO(str(path))


def detect_array(image: np.ndarray, model: YOLO, confidence: float = 0.25,
                 image_size: int = 640) -> list[dict[str, Any]]:
    if image is None or image.size == 0 or image.ndim not in (2, 3):
        raise ValueError("A non-empty image array is required.")
    height, width = image.shape[:2]
    result = model.predict(source=image, imgsz=image_size, conf=confidence, verbose=False)[0]
    detections: list[dict[str, Any]] = []
    if result.boxes is None:
        return detections
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
        detections.append({
            "box": [float(x1), float(y1), float(x2), float(y2)],
            "confidence": float(box.conf[0].cpu()),
            "class_id": int(box.cls[0].cpu()),
            "class_name": "pothole",
        })
    return detections


def detect_path(image_path: str | Path, model: YOLO, confidence: float = 0.25,
                image_size: int = 640) -> tuple[np.ndarray, list[dict[str, Any]]]:
    import cv2
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode image: {image_path}")
    return image, detect_array(image, model, confidence, image_size)
