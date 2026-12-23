"""CLI for generating an explicit synthetic road metadata/features table."""

from src.features.feature_engineering import build_training_table, main as _feature_main

__all__ = ["build_training_table"]


if __name__ == "__main__":
    raise SystemExit(_feature_main())
