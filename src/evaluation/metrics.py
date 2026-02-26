"""Evaluation logic for anomaly detection outputs."""

from __future__ import annotations

import pandas as pd


def anomaly_summary(preds: pd.Series, anomaly_label: int = -1) -> dict[str, float]:
    """Return anomaly count and anomaly rate for a prediction series."""
    n = len(preds)
    count = int((preds == anomaly_label).sum())
    rate = float(count / n) if n else 0.0
    return {"count": count, "rate": rate}


def method_overlap(
    iqr_sample_flags: pd.Series,
    svm_predictions: pd.Series,
    iso_predictions: pd.Series,
) -> dict[str, object]:
    """Return overlap statistics across the three detection approaches."""
    overlap = pd.DataFrame(
        {
            "IQR": iqr_sample_flags.astype(int),
            "OneClassSVM": svm_predictions.replace({1: 0, -1: 1}).astype(int),
            "IsolationForest": iso_predictions.replace({1: 0, -1: 1}).astype(int),
        }
    )

    counts_by_method = overlap.sum(axis=0).to_dict()
    overlap_counts = (
        overlap.loc[overlap.sum(axis=1) > 0]
        .sum(axis=1)
        .value_counts()
        .sort_index()
        .to_dict()
    )
    flagged_by_all = int((overlap.sum(axis=1) == 3).sum())

    return {
        "counts_by_method": counts_by_method,
        "overlap_counts": overlap_counts,
        "flagged_by_all_three": flagged_by_all,
    }
