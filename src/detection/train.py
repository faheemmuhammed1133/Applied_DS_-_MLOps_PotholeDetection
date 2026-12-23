"""Train a pothole-only YOLO model and evaluate it on the held-out split."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import torch
from ultralytics import YOLO

from src.evaluation.detection_metrics import detection_metrics


def train_detector(data_yaml: Path, output_model: Path = Path("models/pothole_detector.pt"),
                   epochs: int = 5, image_size: int = 320, fraction: float = 0.25,
                   seed: int = 42, device: str = "cpu", model_config: str = "yolo11n.yaml",
                   max_fps_images: int = 64) -> dict[str, Any]:
    if not data_yaml.is_file():
        raise FileNotFoundError(f"YOLO data configuration not found: {data_yaml}")
    if not (0 < fraction <= 1):
        raise ValueError("fraction must be in (0, 1].")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    output_model.parent.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{Path('database/mlflow.db').resolve()}"
    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri
    mlflow.set_tracking_uri(tracking_uri)
    model = YOLO(model_config)
    train_result = model.train(
        data=str(data_yaml.resolve()),
        epochs=epochs,
        imgsz=image_size,
        fraction=fraction,
        seed=seed,
        deterministic=True,
        device=device,
        workers=0,
        batch=8,
        patience=max(epochs, 5),
        project="runs/detect",
        name=f"roadguard_{epochs}ep_{int(fraction * 100)}pct",
        exist_ok=True,
        cache=False,
        plots=True,
        verbose=True,
    )
    best_weights = Path(model.trainer.best)
    if not best_weights.exists():
        raise FileNotFoundError(f"Training completed without a best checkpoint: {best_weights}")
    shutil.copy2(best_weights, output_model)
    model_version = f"detector-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    version_dir = output_model.parent / "versions" / model_version
    version_dir.mkdir(parents=True, exist_ok=True)
    versioned_weights = version_dir / "pothole_detector.pt"
    shutil.copy2(best_weights, versioned_weights)

    evaluated = YOLO(str(output_model))
    val_result = evaluated.val(data=str(data_yaml.resolve()), split="test", imgsz=image_size,
                               device=device, workers=0, plots=True, verbose=False)
    metrics = detection_metrics(val_result)

    test_images = Path(data_yaml).parent / "images" / "test"
    image_paths = sorted(p for p in test_images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    sample = image_paths[:max_fps_images]
    inference_seconds = 0.0
    if sample:
        start = time.perf_counter()
        list(evaluated.predict(source=[str(path) for path in sample], imgsz=image_size,
                               device=device, verbose=False, stream=True))
        inference_seconds = time.perf_counter() - start
    fps = len(sample) / inference_seconds if inference_seconds > 0 else 0.0
    metrics.update({"fps_sample": float(fps), "fps_images": float(len(sample))})

    run_dir = Path(model.trainer.save_dir)
    initialization = (
        f"pretrained Ultralytics checkpoint: {model_config}"
        if str(model_config).lower().endswith(".pt")
        else f"random initialization from {model_config}; no pretrained checkpoint loaded"
    )
    result = {
        "model": "YOLO11n",
        "initialization": initialization,
        "weights": str(output_model),
        "model_version": model_version,
        "versioned_weights": str(versioned_weights),
        "data": str(data_yaml.resolve()),
        "epochs_requested": epochs,
        "training_fraction": fraction,
        "image_size": image_size,
        "device": device,
        "training_run_dir": str(run_dir),
        "metrics": metrics,
        "caveat": "A short CPU run is a pipeline baseline; it is not a production-quality detector benchmark.",
    }
    metrics_path = Path("reports") / "detection_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    metadata_path = output_model.with_name("detector_metadata.json")
    metadata_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    mlflow.set_experiment("RoadGuard-AI-Detection")
    with mlflow.start_run(run_name=f"yolo11n-{epochs}ep-{fraction:g}fraction"):
        mlflow.log_params({"architecture": "YOLO11n", "initialization": "random", "epochs": epochs,
                           "fraction": fraction, "image_size": image_size, "device": device, "seed": seed})
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(metrics_path))
        mlflow.log_artifact(str(metadata_path))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("dataset/processed/rdd2022_india/data.yaml"))
    parser.add_argument("--weights", type=Path, default=Path("models/pothole_detector.pt"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model-config", default="yolo11n.yaml")
    parser.add_argument("--fps-images", type=int, default=64)
    args = parser.parse_args()
    print(json.dumps(train_detector(args.data, args.weights, args.epochs, args.imgsz,
                                    args.fraction, args.seed, args.device,
                                    args.model_config, args.fps_images), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
