"""Tests for MissingValueHandler."""

import numpy as np
import pandas as pd
import pytest

from dataforge.transformers.missing_values import MissingValueHandler


@pytest.fixture()
def numeric_df():
    """Small numeric DataFrame with known missing values."""
    return pd.DataFrame(
        {
            "a": [1.0, 2.0, np.nan, 4.0, 5.0],
            "b": [10.0, np.nan, np.nan, 40.0, 50.0],
        }
    )


@pytest.fixture()
def mixed_df():
    """Mixed numeric + categorical DataFrame."""
    return pd.DataFrame(
        {
            "score": [10.0, np.nan, 30.0],
            "category": ["cat", None, "dog"],
        }
    )


# ── Happy-path tests ──────────────────────────────────────────────────────────


class TestMeanStrategy:
    def test_fill_values_computed(self, numeric_df):
        handler = MissingValueHandler(strategy="mean")
        handler.fit(numeric_df)
        assert "a" in handler.fill_values_
        assert abs(handler.fill_values_["a"] - 3.0) < 1e-6  # mean of [1,2,4,5]

    def test_no_nans_after_transform(self, numeric_df):
        handler = MissingValueHandler(strategy="mean")
        result = handler.fit_transform(numeric_df)
        assert result.isna().sum().sum() == 0

    def test_input_not_mutated(self, numeric_df):
        original_nulls = numeric_df.isna().sum().sum()
        handler = MissingValueHandler(strategy="mean")
        handler.fit_transform(numeric_df)
        assert numeric_df.isna().sum().sum() == original_nulls


class TestMedianStrategy:
    def test_median_fill(self, numeric_df):
        handler = MissingValueHandler(strategy="median")
        handler.fit(numeric_df)
        # median of [1,2,4,5] = 3.0
        assert abs(handler.fill_values_["a"] - 3.0) < 1e-6

    def test_no_nans_after_transform(self, numeric_df):
        handler = MissingValueHandler(strategy="median")
        result = handler.fit_transform(numeric_df)
        assert result.isna().sum().sum() == 0


class TestModeStrategy:
    def test_mode_fill_numeric(self):
        df = pd.DataFrame({"x": [1.0, 1.0, 2.0, np.nan]})
        handler = MissingValueHandler(strategy="mode")
        handler.fit(df)
        assert handler.fill_values_["x"] == 1.0

    def test_mode_fill_categorical(self, mixed_df):
        handler = MissingValueHandler(strategy="mode")
        result = handler.fit_transform(mixed_df)
        # NaN in "category" should be filled with most frequent value
        assert result["category"].isna().sum() == 0


class TestKNNStrategy:
    def test_knn_no_nans(self, numeric_df):
        handler = MissingValueHandler(strategy="knn")
        result = handler.fit_transform(numeric_df)
        assert result[["a", "b"]].isna().sum().sum() == 0


class TestCategoricalFallback:
    def test_categorical_always_uses_mode(self, mixed_df):
        """Even with strategy='mean', categorical columns fall back to mode."""
        handler = MissingValueHandler(strategy="mean")
        result = handler.fit_transform(mixed_df)
        assert result["category"].isna().sum() == 0


# ── Edge cases ────────────────────────────────────────────────────────────────


class TestEdgeCases:
    def test_all_null_column(self):
        """All-null column: fill value should be None/NaN, no crash."""
        df = pd.DataFrame({"x": [np.nan, np.nan, np.nan]})
        handler = MissingValueHandler(strategy="mean", columns=["x"])
        handler.fit(df)
        result = handler.transform(df)
        # Fill value is NaN itself, column stays NaN — no error
        assert isinstance(result, pd.DataFrame)

    def test_empty_dataframe(self):
        df = pd.DataFrame({"a": pd.Series([], dtype=float)})
        handler = MissingValueHandler(strategy="mean")
        handler.fit(df)
        result = handler.transform(df)
        assert result.empty

    def test_transform_before_fit_raises(self):
        handler = MissingValueHandler(strategy="mean")
        with pytest.raises(ValueError, match="not been fitted"):
            handler.transform(pd.DataFrame({"a": [1.0]}))

    def test_explicit_columns_subset(self):
        """Only specified columns should be imputed."""
        df = pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, 2.0]})
        handler = MissingValueHandler(strategy="mean", columns=["a"])
        result = handler.fit_transform(df)
        # 'a' should be filled, 'b' still has a NaN
        assert result["a"].isna().sum() == 0
        assert result["b"].isna().sum() == 1

    def test_invalid_strategy_raises(self):
        with pytest.raises(ValueError):
            MissingValueHandler(strategy="invalid")  # type: ignore
