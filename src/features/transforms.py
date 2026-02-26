"""Feature transformation functions."""

from __future__ import annotations

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def standardize_features(
    df: pd.DataFrame, scaler: StandardScaler | None = None
) -> tuple[pd.DataFrame, StandardScaler]:
    """Apply z-score scaling to all columns."""
    scaler = scaler or StandardScaler()
    scaled = scaler.fit_transform(df)
    transformed = pd.DataFrame(scaled, columns=df.columns, index=df.index)
    return transformed, scaler


def reduce_with_pca(
    df: pd.DataFrame, n_components: int = 2
) -> tuple[pd.DataFrame, PCA]:
    """Reduce transformed feature space for visualization and diagnostics."""
    pca = PCA(n_components=n_components)
    reduced = pca.fit_transform(df)
    cols = [f"PC{i + 1}" for i in range(n_components)]
    return pd.DataFrame(reduced, columns=cols, index=df.index), pca
