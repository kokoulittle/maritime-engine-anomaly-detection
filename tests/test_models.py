from pathlib import Path

import pytest

pytest.importorskip("sklearn")

from src.data.io import load_engine_data
from src.features.transforms import standardize_features
from src.models.detectors import iqr_flags, run_isolation_forest, run_one_class_svm


def test_iqr_flags_creates_expected_columns() -> None:
    df = load_engine_data(Path("tests/fixtures/engine_sample.csv"))
    flagged = iqr_flags(df)

    assert "Sample_Outlier_1" in flagged.columns
    assert flagged["Sample_Outlier_1"].sum() >= 1


def test_model_detectors_return_prediction_series() -> None:
    df = load_engine_data(Path("tests/fixtures/engine_sample.csv"))
    scaled_df, _ = standardize_features(df)

    svm_preds, _ = run_one_class_svm(scaled_df, nu=0.1, gamma=0.2)
    iso_preds, _ = run_isolation_forest(df, contamination=0.1, random_state=42)

    assert set(svm_preds.unique()).issubset({-1, 1})
    assert set(iso_preds.unique()).issubset({-1, 1})
    assert len(svm_preds) == len(df)
    assert len(iso_preds) == len(df)
