"""Pipeline orchestration for anomaly detection workflow."""

from __future__ import annotations

from src.data.io import load_engine_data, validate_engine_data
from src.evaluation.metrics import anomaly_summary, method_overlap
from src.features.transforms import reduce_with_pca, standardize_features
from src.models.detectors import iqr_flags, run_isolation_forest, run_one_class_svm
from src.utils.config import PipelineConfig


def run_pipeline(config: PipelineConfig | None = None) -> dict[str, object]:
    """Execute full anomaly detection pipeline and return summary artifacts."""
    cfg = config or PipelineConfig()

    df = load_engine_data(cfg.data_path)
    validate_engine_data(df)

    iqr_df = iqr_flags(df)
    df_scaled, scaler = standardize_features(df)
    pca_2d, pca_model = reduce_with_pca(df_scaled)

    svm_preds, svm_model = run_one_class_svm(
        df_scaled, nu=cfg.svm_nu, gamma=cfg.svm_gamma
    )
    iso_preds, iso_model = run_isolation_forest(
        df, contamination=cfg.iso_contamination, random_state=cfg.random_state
    )

    return {
        "iqr": anomaly_summary(iqr_df["Sample_Outlier_1"], anomaly_label=1),
        "one_class_svm": anomaly_summary(svm_preds, anomaly_label=-1),
        "isolation_forest": anomaly_summary(iso_preds, anomaly_label=-1),
        "overlap": method_overlap(iqr_df["Sample_Outlier_1"], svm_preds, iso_preds),
        "artifacts": {
            "scaler": scaler,
            "pca": pca_model,
            "svm_model": svm_model,
            "isolation_forest_model": iso_model,
            "pca_2d": pca_2d,
        },
    }
