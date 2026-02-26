"""Data loading and validation utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

EXPECTED_COLUMNS = [
    "Engine rpm",
    "Lub oil pressure",
    "Fuel pressure",
    "Coolant pressure",
    "lub oil temp",
    "Coolant temp",
]


def load_engine_data(path: str | Path) -> pd.DataFrame:
    """Load engine telemetry dataset from a CSV path."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Add engine.csv under data/raw/."
        )
    df = pd.read_csv(csv_path)
    missing_columns = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    return df[EXPECTED_COLUMNS].copy()


def validate_engine_data(df: pd.DataFrame, min_rows: int = 10) -> None:
    """Validate schema and minimum shape for modeling routines."""
    if df.shape[0] < min_rows:
        raise ValueError(f"Expected at least {min_rows} rows, got {df.shape[0]}")
    if df.shape[1] != len(EXPECTED_COLUMNS):
        raise ValueError(
            f"Expected {len(EXPECTED_COLUMNS)} columns, got {df.shape[1]}"
        )
    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise TypeError(f"Non-numeric columns detected: {non_numeric}")
