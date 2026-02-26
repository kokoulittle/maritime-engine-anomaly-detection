"""Central configuration for runtime paths and model settings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration container for project-level defaults."""

    data_path: Path = Path("data/raw/engine.csv")
    output_path: Path = Path("reports/metrics_summary.json")
    svm_nu: float = 0.026
    svm_gamma: float = 0.2
    iso_contamination: float = 0.026
    random_state: int = 42
