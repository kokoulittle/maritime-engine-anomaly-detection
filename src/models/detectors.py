"""Anomaly detection model wrappers."""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM


def iqr_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-feature IQR outlier flags and sample-level thresholds."""
    base = df.select_dtypes(include="number").copy()
    outlier_flags = pd.DataFrame(index=base.index)

    for col in base.columns:
        q1 = base[col].quantile(0.25)
        q3 = base[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_flags[f"{col}_outliers"] = ((base[col] < lower) | (base[col] > upper)).astype(int)

    result = base.join(outlier_flags)
    feature_flag_cols = [c for c in result.columns if c.endswith("_outliers")]
    flag_sums = result[feature_flag_cols].sum(axis=1)
    result["Sample_Outlier"] = (flag_sums >= 1).astype(int)
    result["Sample_Outlier_1"] = (flag_sums >= 2).astype(int)
    result["Sample_Outlier_2"] = (flag_sums >= 3).astype(int)
    return result


def run_one_class_svm(
    df_scaled: pd.DataFrame, nu: float = 0.026, gamma: float | str = 0.2
) -> tuple[pd.Series, OneClassSVM]:
    """Run One-Class SVM and return prediction labels: 1 normal, -1 anomaly."""
    model = OneClassSVM(kernel="rbf", nu=nu, gamma=gamma)
    preds = pd.Series(model.fit_predict(df_scaled), index=df_scaled.index, name="anomaly")
    return preds, model


def run_isolation_forest(
    df: pd.DataFrame,
    contamination: float = 0.026,
    random_state: int = 42,
    n_estimators: int = 100,
) -> tuple[pd.Series, IsolationForest]:
    """Run Isolation Forest and return prediction labels: 1 normal, -1 anomaly."""
    model = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=n_estimators,
    )
    preds = pd.Series(model.fit_predict(df), index=df.index, name="anomaly")
    return preds, model
