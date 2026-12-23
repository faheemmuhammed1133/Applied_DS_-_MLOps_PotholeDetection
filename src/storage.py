"""SQLite persistence for prediction history, human reviews, and dataset rows."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_DB = Path(os.getenv("ROADGUARD_DB", "database/roadguard.db"))


def _connect(db_path: str | Path = DEFAULT_DB) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=20)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database(db_path: str | Path = DEFAULT_DB) -> None:
    with _connect(db_path) as connection:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS predictions (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                image_name TEXT NOT NULL,
                detection_count INTEGER NOT NULL,
                priority_score REAL,
                priority TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                features_json TEXT NOT NULL,
                detections_json TEXT NOT NULL,
                explanation_json TEXT NOT NULL,
                metadata_source TEXT NOT NULL,
                model_version TEXT NOT NULL,
                confidence_threshold REAL NOT NULL DEFAULT 0.25,
                reviewed_priority TEXT,
                review_reason TEXT,
                reviewed_by TEXT,
                reviewed_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_predictions_score ON predictions(priority_score DESC);
            CREATE TABLE IF NOT EXISTS dataset_registry (
                image_id TEXT PRIMARY KEY,
                image_path TEXT NOT NULL,
                split TEXT NOT NULL,
                pothole_count INTEGER NOT NULL,
                priority_score REAL,
                priority TEXT NOT NULL,
                metadata_source TEXT NOT NULL,
                details_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_registry_score ON dataset_registry(priority_score DESC);
        """)


def save_prediction(result: dict[str, Any], db_path: str | Path = DEFAULT_DB) -> str:
    initialize_database(db_path)
    prediction_id = str(uuid.uuid4())
    row = (
        prediction_id,
        datetime.now(timezone.utc).isoformat(),
        result["image_name"],
        int(result["detection_count"]),
        result.get("priority_score"),
        result["priority"],
        json.dumps(result.get("metadata", {})),
        json.dumps(result.get("features", {})),
        json.dumps(result.get("detections", [])),
        json.dumps(result.get("explanation", {})),
        result.get("metadata_source", "user_supplied"),
        result.get("model_version", "unknown"),
        float(result.get("confidence_threshold", 0.25)),
    )
    with _connect(db_path) as connection:
        connection.execute("""INSERT INTO predictions (
            id, created_at, image_name, detection_count, priority_score, priority,
            metadata_json, features_json, detections_json, explanation_json,
            metadata_source, model_version, confidence_threshold
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", row)
    return prediction_id


def list_predictions(limit: int = 100, priority: str | None = None,
                     db_path: str | Path = DEFAULT_DB) -> list[dict[str, Any]]:
    initialize_database(db_path)
    sql = "SELECT * FROM predictions"
    args: list[Any] = []
    if priority:
        sql += " WHERE priority = ?"
        args.append(priority)
    sql += " ORDER BY created_at DESC LIMIT ?"
    args.append(max(1, min(int(limit), 1000)))
    with _connect(db_path) as connection:
        records = connection.execute(sql, args).fetchall()
    result = []
    for record in records:
        item = dict(record)
        for key in ("metadata_json", "features_json", "detections_json", "explanation_json"):
            item[key.removesuffix("_json")] = json.loads(item.pop(key))
        result.append(item)
    return result


def get_prediction(prediction_id: str, db_path: str | Path = DEFAULT_DB) -> dict[str, Any] | None:
    predictions = list_predictions(limit=1000, db_path=db_path)
    return next((item for item in predictions if item["id"] == prediction_id), None)


def save_review(prediction_id: str, reviewed_priority: str, reason: str,
                reviewed_by: str = "reviewer", db_path: str | Path = DEFAULT_DB) -> bool:
    initialize_database(db_path)
    with _connect(db_path) as connection:
        cursor = connection.execute("""UPDATE predictions
            SET reviewed_priority = ?, review_reason = ?, reviewed_by = ?, reviewed_at = ?
            WHERE id = ?""", (reviewed_priority, reason.strip(), reviewed_by.strip() or "reviewer",
                                 datetime.now(timezone.utc).isoformat(), prediction_id))
        return cursor.rowcount > 0


def upsert_registry(rows: list[dict[str, Any]], db_path: str | Path = DEFAULT_DB) -> int:
    initialize_database(db_path)
    with _connect(db_path) as connection:
        connection.executemany("""INSERT INTO dataset_registry (
            image_id, image_path, split, pothole_count, priority_score, priority,
            metadata_source, details_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(image_id) DO UPDATE SET
            image_path=excluded.image_path, split=excluded.split,
            pothole_count=excluded.pothole_count, priority_score=excluded.priority_score,
            priority=excluded.priority, metadata_source=excluded.metadata_source,
            details_json=excluded.details_json""",
            [(row["image_id"], row["image_path"], row["split"], int(float(row["pothole_count"])),
              (float(row["priority_score"]) if row.get("priority_score") not in (None, "") else None),
              row["priority"], row.get("metadata_source", "simulated"),
              json.dumps(row)) for row in rows])
    return len(rows)


def list_registry(limit: int = 100, priority: str | None = None,
                  db_path: str | Path = DEFAULT_DB) -> list[dict[str, Any]]:
    initialize_database(db_path)
    sql = "SELECT * FROM dataset_registry"
    args: list[Any] = []
    if priority:
        sql += " WHERE priority = ?"
        args.append(priority)
    sql += " ORDER BY (priority_score IS NULL) ASC, priority_score DESC, image_id LIMIT ?"
    args.append(max(1, min(int(limit), 10000)))
    with _connect(db_path) as connection:
        records = connection.execute(sql, args).fetchall()
    result = []
    for record in records:
        item = dict(record)
        item["details"] = json.loads(item.pop("details_json"))
        result.append(item)
    return result


def monitoring_summary(db_path: str | Path = DEFAULT_DB) -> dict[str, Any]:
    initialize_database(db_path)
    with _connect(db_path) as connection:
        total = connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        scored = connection.execute("SELECT COUNT(*), AVG(priority_score), MIN(priority_score), MAX(priority_score) FROM predictions WHERE priority_score IS NOT NULL").fetchone()
        priorities = connection.execute("SELECT priority, COUNT(*) AS count FROM predictions GROUP BY priority").fetchall()
        reviewed = connection.execute("SELECT COUNT(*), SUM(CASE WHEN reviewed_priority = priority THEN 1 ELSE 0 END) FROM predictions WHERE reviewed_priority IS NOT NULL").fetchone()
        missing_metadata = connection.execute("SELECT COUNT(*) FROM predictions WHERE metadata_source = 'missing'").fetchone()[0]
    reviewed_count = int(reviewed[0] or 0)
    agrees = int(reviewed[1] or 0)
    return {
        "prediction_count": int(total),
        "scored_prediction_count": int(scored[0] or 0),
        "mean_score": float(scored[1]) if scored[1] is not None else None,
        "minimum_score": float(scored[2]) if scored[2] is not None else None,
        "maximum_score": float(scored[3]) if scored[3] is not None else None,
        "priority_distribution": {row["priority"]: int(row["count"]) for row in priorities},
        "missing_metadata_count": int(missing_metadata),
        "review_count": reviewed_count,
        "review_agreement_rate": agrees / reviewed_count if reviewed_count else None,
    }
