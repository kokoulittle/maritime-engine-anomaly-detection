from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")

from src.data.io import load_engine_data
from src.features.transforms import reduce_with_pca, standardize_features


def test_standardize_features_returns_centered_data() -> None:
    df = load_engine_data(Path("tests/fixtures/engine_sample.csv"))
    scaled_df, _ = standardize_features(df)

    assert scaled_df.shape == df.shape
    assert np.allclose(scaled_df.mean().values, 0.0, atol=1e-7)


def test_reduce_with_pca_has_expected_dimensions() -> None:
    df = load_engine_data(Path("tests/fixtures/engine_sample.csv"))
    scaled_df, _ = standardize_features(df)
    reduced_df, pca_model = reduce_with_pca(scaled_df, n_components=2)

    assert reduced_df.shape == (len(df), 2)
    assert pca_model.n_components_ == 2
