from src.storage import initialize_database, list_predictions, list_registry, save_prediction, save_review, upsert_registry


def test_prediction_review_and_registry_sorting(tmp_path):
    database = tmp_path / "roadguard.db"
    initialize_database(database)
    result = {
        "image_name": "road.jpg", "detection_count": 1, "priority_score": 83.0,
        "priority": "Critical", "metadata": {"traffic_vehicles_day": 1200},
        "features": {"pothole_count": 1}, "detections": [], "explanation": {},
        "metadata_source": "user_supplied", "model_version": "test",
    }
    prediction_id = save_prediction(result, database)
    assert save_review(prediction_id, "Medium", "Crew confirmed moderate issue", "reviewer", database)
    rows = list_predictions(db_path=database)
    assert rows[0]["reviewed_priority"] == "Medium"
    upsert_registry([
        {"image_id": "a", "image_path": "/tmp/a.jpg", "split": "test", "pothole_count": "1",
         "priority_score": "80.5", "priority": "Critical", "metadata_source": "simulated"},
        {"image_id": "b", "image_path": "/tmp/b.jpg", "split": "test", "pothole_count": "0",
         "priority_score": "", "priority": "No pothole detected", "metadata_source": "simulated"},
    ], database)
    registry = list_registry(db_path=database)
    assert registry[0]["image_id"] == "a"
