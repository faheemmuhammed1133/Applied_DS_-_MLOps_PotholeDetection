from src.features.feature_engineering import (
    baseline_priority_score,
    extract_detection_features,
    normalize_metadata,
    priority_category,
    simulated_metadata,
)


def test_no_detection_has_no_priority_score():
    visual = extract_detection_features([], 100, 100)
    metadata = normalize_metadata(900, 120, 8)
    assert baseline_priority_score(visual, metadata) is None
    assert priority_category(None, 0) == "No pothole detected"


def test_detection_features_are_normalized_and_counted():
    visual = extract_detection_features([{"box": [10, 20, 30, 60], "confidence": 0.9}], 100, 100)
    assert visual["pothole_count"] == 1
    assert visual["total_area_fraction"] == 0.08
    assert 0 <= visual["severity_norm"] <= 1


def test_metadata_is_deterministic_and_clipped():
    assert simulated_metadata("image-1", 7) == simulated_metadata("image-1", 7)
    normalized = normalize_metadata(100000, 100000, 100000)
    assert all(value == 1 for value in normalized.values())


def test_priority_thresholds_are_explicit():
    assert priority_category(70, 1) == "Critical"
    assert priority_category(40, 1) == "Medium"
    assert priority_category(39.9, 1) == "Low"
