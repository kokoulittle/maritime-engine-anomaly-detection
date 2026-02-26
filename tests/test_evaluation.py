import pandas as pd

from src.evaluation.metrics import anomaly_summary, method_overlap


def test_anomaly_summary_computes_count_and_rate() -> None:
    preds = pd.Series([1, -1, -1, 1, 1], name="anomaly")
    summary = anomaly_summary(preds, anomaly_label=-1)

    assert summary["count"] == 2
    assert summary["rate"] == 0.4


def test_method_overlap_returns_consistent_totals() -> None:
    iqr = pd.Series([0, 1, 1, 0, 1])
    svm = pd.Series([1, -1, -1, 1, 1])
    iso = pd.Series([1, -1, 1, 1, -1])

    overlap = method_overlap(iqr, svm, iso)

    assert overlap["counts_by_method"]["IQR"] == 3
    assert overlap["counts_by_method"]["OneClassSVM"] == 2
    assert overlap["counts_by_method"]["IsolationForest"] == 2
    assert overlap["flagged_by_all_three"] == 1
