"""Command-line entry point for anomaly pipeline execution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.pipeline import run_pipeline
from src.utils.config import PipelineConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run engine anomaly detection pipeline")
    parser.add_argument("--data-path", type=Path, default=Path("data/raw/engine.csv"))
    parser.add_argument(
        "--output-path", type=Path, default=Path("reports/metrics_summary.json")
    )
    parser.add_argument("--svm-nu", type=float, default=0.026)
    parser.add_argument("--svm-gamma", type=float, default=0.2)
    parser.add_argument("--iso-contamination", type=float, default=0.026)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PipelineConfig(
        data_path=args.data_path,
        output_path=args.output_path,
        svm_nu=args.svm_nu,
        svm_gamma=args.svm_gamma,
        iso_contamination=args.iso_contamination,
        random_state=args.random_state,
    )

    results = run_pipeline(config)

    output_payload = {
        "iqr": results["iqr"],
        "one_class_svm": results["one_class_svm"],
        "isolation_forest": results["isolation_forest"],
        "overlap": results["overlap"],
    }

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    with config.output_path.open("w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    print(json.dumps(output_payload, indent=2))


if __name__ == "__main__":
    main()
