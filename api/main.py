"""RoadGuard AI HTTP prediction service."""

from __future__ import annotations

import csv
import json
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.detection.predict import load_detector
from src.evaluation.monitoring import drift_report
from src.prioritisation.predict import load_priority_model
from src.service import predict_image
from src.storage import (initialize_database, list_predictions, list_registry, monitoring_summary,
                         save_prediction, save_review, upsert_registry)


APP_TITLE = "RoadGuard AI"
DB_PATH = Path(os.getenv("ROADGUARD_DB", "database/roadguard.db"))
FEATURE_TABLE = Path(os.getenv("ROADGUARD_FEATURE_TABLE", "dataset/processed/priority_features.csv"))
DETECTOR_PATH = Path(os.getenv("ROADGUARD_DETECTOR", "models/pothole_detector.pt"))
PRIORITY_PATH = Path(os.getenv("ROADGUARD_PRIORITY_MODEL", "models/priority_model.pkl"))
MAX_UPLOAD_BYTES = 15 * 1024 * 1024

@asynccontextmanager
async def lifespan(_app: FastAPI):
    initialize_database(DB_PATH)
    yield


app = FastAPI(title=APP_TITLE, version="1.0.0",
              description="Pothole detection and illustrative repair prioritisation.", lifespan=lifespan)


@lru_cache(maxsize=1)
def detector():
    return load_detector(DETECTOR_PATH)


@lru_cache(maxsize=1)
def priority_artifact():
    return load_priority_model(PRIORITY_PATH)


class ReviewRequest(BaseModel):
    reviewed_priority: str = Field(pattern="^(Critical|Medium|Low|No pothole detected)$")
    reason: str = Field(min_length=3, max_length=2000)
    reviewed_by: str = Field(default="reviewer", max_length=120)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": APP_TITLE}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    traffic_vehicles_day: float | None = Form(default=None, ge=0),
    annual_rainfall_mm: float | None = Form(default=None, ge=0),
    road_age_years: float | None = Form(default=None, ge=0),
    confidence: float = Form(default=0.25, ge=0.01, le=0.99),
) -> dict[str, Any]:
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload a supported image file.")
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 15 MB upload limit.")
    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise HTTPException(status_code=400, detail="The uploaded file is not a decodable image.")
    supplied = [traffic_vehicles_day, annual_rainfall_mm, road_age_years]
    if any(value is not None for value in supplied) and not all(value is not None for value in supplied):
        raise HTTPException(status_code=422, detail="Provide all three road metadata values or leave all blank.")
    metadata = None if all(value is None for value in supplied) else {
        "traffic_vehicles_day": float(traffic_vehicles_day),
        "annual_rainfall_mm": float(annual_rainfall_mm),
        "road_age_years": float(road_age_years),
    }
    try:
        result = predict_image(image, Path(file.filename or "upload").name, metadata,
                               detector(), priority_artifact(), confidence=confidence)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result["id"] = save_prediction(result, DB_PATH)
    return result


@app.get("/predictions")
def predictions(limit: int = 100, priority: str | None = None) -> list[dict[str, Any]]:
    return list_predictions(limit=limit, priority=priority, db_path=DB_PATH)


@app.post("/predictions/{prediction_id}/review")
def review(prediction_id: str, request: ReviewRequest) -> dict[str, str]:
    updated = save_review(prediction_id, request.reviewed_priority, request.reason,
                          request.reviewed_by, DB_PATH)
    if not updated:
        raise HTTPException(status_code=404, detail="Prediction not found.")
    return {"status": "review_saved", "id": prediction_id}


@app.get("/registry")
def registry(limit: int = 1000, priority: str | None = None) -> list[dict[str, Any]]:
    rows = list_registry(limit=limit, priority=priority, db_path=DB_PATH)
    if rows or not FEATURE_TABLE.exists():
        return rows
    with FEATURE_TABLE.open(newline="", encoding="utf-8") as handle:
        loaded = list(csv.DictReader(handle))
    upsert_registry(loaded, DB_PATH)
    return list_registry(limit=limit, priority=priority, db_path=DB_PATH)


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, path in (("detection", Path("reports/detection_metrics.json")),
                      ("priority", Path("reports/priority_metrics.json")),
                      ("detector_metadata", Path("models/detector_metadata.json")),
                      ("priority_model_metadata", Path("models/priority_model_metadata.json"))):
        output[key] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return output


@app.get("/monitoring/drift")
def monitoring() -> dict[str, Any]:
    return drift_report(FEATURE_TABLE)


@app.get("/monitoring/summary")
def monitoring_stats() -> dict[str, Any]:
    return monitoring_summary(DB_PATH)
