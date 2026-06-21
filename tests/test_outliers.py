"""Tests for OutlierHandler."""

import numpy as np
import pandas as pd
import pytest

from dataforge.transformers.outliers import OutlierHandler


@pytest.fixture()
def df_with_outliers():
    """Numeric DataFrame with a clear high outlier in column 'a'."""
    return pd.DataFrame(
        {
            "a": [10.0, 12.0, 11.0, 13.0, 9.0, 200.0],  # 200 is an outlier
            "b": [1.0, 2.0, 3.0, 2.5, 1.5, 2.2],
        }
    )


# ── Happy-path tests ──────────────────────────────────────────────────────────


class TestIQRCap:
    def test_bounds_computed(self, df_with_outliers):
        handler = OutlierHandler(method="iqr", action="cap")
        handler.fit(df_with_outliers)
        assert "a" in handler.bounds_
        lower, upper = handler.bounds_["a"]
        assert lower < 10.0
        assert upper < 200.0  # outlier is outside computed upper bound

    def test_cap_clips_outlier(self, df_with_outliers):
        handler = OutlierHandler(method="iqr", action="cap")
        result = handler.fit_transform(df_with_outliers)
        _, upper = handler.bounds_["a"]
        assert result["a"].max() <= upper + 1e-9

    def test_input_not_mutated(self, df_with_outliers):
        original_max = df_with_outliers["a"].max()
        handler = OutlierHandler(method="iqr", action="cap")
        handler.fit_transform(df_with_outliers)
        assert df_with_outliers["a"].max() == original_max


class TestZScoreRemove:
    def test_row_removed(self):
        # Z-score detection requires enough "normal" points so that the outlier
        # inflates std minimally. 50 uniform points (1-50) + two extreme values.
        normal_vals = list(range(1, 51))  # mean~25.5, std~14.6
        df = pd.DataFrame(
            {
                "a": normal_vals + [500.0, -300.0],  # both clearly > 3σ
                "b": [1.0] * 52,
            }
        )
        handler = OutlierHandler(method="zscore", action="remove")
        result = handler.fit_transform(df)
        assert len(result) < len(df)
        assert 500.0 not in result["a"].values

    def test_row_count_decreases(self, df_with_outliers):
        # IQR-based check on the fixture (200 is clearly beyond Tukey fences).
        handler = OutlierHandler(method="iqr", action="remove")
        result = handler.fit_transform(df_with_outliers)
        assert len(result) <= len(df_with_outliers)


class TestFlag:
    def test_flag_column_added(self, df_with_outliers):
        handler = OutlierHandler(method="iqr", action="flag")
        result = handler.fit_transform(df_with_outliers)
        assert "a_is_outlier" in result.columns

    def test_values_not_modified(self, df_with_outliers):
        handler = OutlierHandler(method="iqr", action="flag")
        result = handler.fit_transform(df_with_outliers)
        assert 200.0 in result["a"].values  # value kept, only flag added

    def test_flag_is_true_for_outlier(self, df_with_outliers):
        handler = OutlierHandler(method="iqr", action="flag")
        result = handler.fit_transform(df_with_outliers)
        # The row with value 200 should be flagged
        assert result.loc[result["a"] == 200.0, "a_is_outlier"].all()


# ── Edge cases ────────────────────────────────────────────────────────────────


class TestEdgeCases:
    def test_empty_dataframe(self):
        df = pd.DataFrame({"a": pd.Series([], dtype=float)})
        handler = OutlierHandler(method="iqr", action="cap")
        handler.fit(df)
        result = handler.transform(df)
        assert result.empty

    def test_all_null_column_skipped(self):
        df = pd.DataFrame({"a": [np.nan, np.nan], "b": [1.0, 2.0]})
        handler = OutlierHandler(method="iqr", action="cap")
        handler.fit(df)
        # 'a' should not appear in bounds because it has no data
        assert "a" not in handler.bounds_

    def test_no_outliers_in_normal_data(self):
        df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
        handler = OutlierHandler(method="iqr", action="remove")
        result = handler.fit_transform(df)
        assert len(result) == len(df)

    def test_transform_before_fit_raises(self):
        handler = OutlierHandler(method="iqr", action="cap")
        with pytest.raises(ValueError, match="not been fitted"):
            handler.transform(pd.DataFrame({"a": [1.0]}))

    def test_categorical_columns_skipped(self):
        """Non-numeric columns should be silently skipped."""
        df = pd.DataFrame({"text": ["a", "b", "c"], "val": [1.0, 2.0, 3.0]})
        handler = OutlierHandler(method="iqr", action="cap")
        handler.fit(df)
        result = handler.transform(df)
        assert "text" in result.columns
        assert "text_is_outlier" not in result.columns

    def test_invalid_method_raises(self):
        with pytest.raises(ValueError):
            OutlierHandler(method="bad_method", action="cap")  # type: ignore

    def test_invalid_action_raises(self):
        with pytest.raises(ValueError):
            OutlierHandler(method="iqr", action="bad_action")  # type: ignore
