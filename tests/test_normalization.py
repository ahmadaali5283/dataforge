"""Tests for the auto-selecting Normalizer transformer."""

import numpy as np
import pandas as pd
import pytest

from dataforge.transformers.normalization import Normalizer


# ── Auto-selection tests ─────────────────────────────────────────────────────


class TestNormalizerAutoSelection:
    def test_skewed_column_gets_robust(self):
        """A highly skewed column with outliers should trigger RobustScaler."""
        # Construct a skewed column: mostly small values with a large outlier
        df = pd.DataFrame({"price": [1, 2, 3, 4, 5, 1000]})
        norm = Normalizer(skew_threshold=1.0, outlier_threshold=0.05, verbose=False)
        norm.fit(df)
        plan = norm.get_scaling_plan()

        assert plan["price"]["method"] == "robust"
        assert abs(plan["price"]["skew"]) > 1.0

    def test_normal_column_gets_standard(self):
        """A normally-distributed column should trigger StandardScaler."""
        rng = np.random.RandomState(42)
        df = pd.DataFrame({"feature": rng.normal(0, 1, 200)})
        norm = Normalizer(skew_threshold=1.0, outlier_threshold=0.05, verbose=False)
        norm.fit(df)
        plan = norm.get_scaling_plan()

        assert plan["feature"]["method"] == "standard"
        assert abs(plan["feature"]["skew"]) < 1.0

    def test_minmax_default_scaler(self):
        """When default_scaler='minmax', non-skewed columns use MinMaxScaler."""
        rng = np.random.RandomState(42)
        df = pd.DataFrame({"feature": rng.normal(0, 1, 200)})
        norm = Normalizer(default_scaler="minmax", verbose=False)
        norm.fit(df)
        plan = norm.get_scaling_plan()

        assert plan["feature"]["method"] == "minmax"

    def test_outlier_proportion_triggers_robust(self):
        """High outlier proportion should trigger RobustScaler even if skew is low."""
        # Symmetric distribution with outliers on both tails → low skew but high outlier %
        data = list(range(1, 101))  # 1..100, roughly uniform
        data += [-1000, 1100, -900, 1200, -800, 1300, -700]  # outliers on both sides
        df = pd.DataFrame({"val": data})
        norm = Normalizer(
            skew_threshold=100.0,  # Very high so skew alone won't trigger
            outlier_threshold=0.01,
            verbose=False,
        )
        norm.fit(df)
        plan = norm.get_scaling_plan()

        assert plan["val"]["method"] == "robust"
        assert plan["val"]["outlier_pct"] > 0.01


# ── Transform correctness ────────────────────────────────────────────────────


class TestNormalizerTransform:
    def test_standard_scaler_output(self):
        """StandardScaler should produce approximately mean=0, std=1."""
        rng = np.random.RandomState(42)
        df = pd.DataFrame({"x": rng.normal(50, 10, 200)})
        norm = Normalizer(skew_threshold=1.0, verbose=False)
        result = norm.fit_transform(df)

        assert abs(result["x"].mean()) < 0.1
        assert abs(result["x"].std() - 1.0) < 0.15

    def test_non_numeric_columns_untouched(self):
        """Categorical columns should not be affected by Normalizer."""
        df = pd.DataFrame({"cat": ["a", "b", "c"], "num": [10.0, 20.0, 30.0]})
        norm = Normalizer(verbose=False)
        result = norm.fit_transform(df)

        assert list(result["cat"]) == ["a", "b", "c"]

    def test_does_not_mutate_input(self):
        """Normalizer.transform() must return a copy, not mutate input."""
        df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
        original = df["x"].tolist()
        norm = Normalizer(verbose=False)
        norm.fit_transform(df)
        assert df["x"].tolist() == original


# ── inverse_transform ─────────────────────────────────────────────────────────


class TestNormalizerInverse:
    def test_inverse_transform_reverses_scaling(self):
        """inverse_transform should recover the original values within float tolerance."""
        rng = np.random.RandomState(42)
        df = pd.DataFrame({"x": rng.normal(100, 15, 50)})
        norm = Normalizer(verbose=False)
        scaled = norm.fit_transform(df)
        recovered = norm.inverse_transform(scaled)

        assert np.allclose(df["x"].values, recovered["x"].values, atol=1e-10)

    def test_inverse_transform_before_fit_raises(self):
        """Calling inverse_transform() before fit() must raise ValueError."""
        norm = Normalizer(verbose=False)
        with pytest.raises(ValueError, match="not been fitted"):
            norm.inverse_transform(pd.DataFrame({"x": [1, 2, 3]}))


# ── Edge cases ────────────────────────────────────────────────────────────────


class TestNormalizerEdgeCases:
    def test_transform_before_fit_raises(self):
        """Calling transform() before fit() must raise ValueError."""
        norm = Normalizer(verbose=False)
        with pytest.raises(ValueError, match="not been fitted"):
            norm.transform(pd.DataFrame({"x": [1, 2, 3]}))

    def test_zero_variance_column_skipped(self):
        """A column with all identical values should be skipped without crashing."""
        df = pd.DataFrame({"constant": [5.0, 5.0, 5.0, 5.0], "var": [1, 2, 3, 4]})
        norm = Normalizer(verbose=False)
        result = norm.fit_transform(df)
        plan = norm.get_scaling_plan()

        # constant column should NOT be in the plan
        assert "constant" not in plan
        # Its values should be untouched
        assert (result["constant"] == 5.0).all()
        # var column should be scaled
        assert "var" in plan

    def test_all_null_column_skipped(self):
        """An entirely null column should be skipped without crashing."""
        df = pd.DataFrame(
            {"empty": pd.Series([np.nan, np.nan, np.nan]), "val": [1.0, 2.0, 3.0]}
        )
        norm = Normalizer(verbose=False)
        result = norm.fit_transform(df)
        plan = norm.get_scaling_plan()

        assert "empty" not in plan
        assert result["empty"].isna().all()

    def test_explicit_columns_parameter(self):
        """Only columns in the `columns` parameter should be scaled."""
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [10.0, 20.0, 30.0]})
        norm = Normalizer(columns=["a"], verbose=False)
        result = norm.fit_transform(df)
        plan = norm.get_scaling_plan()

        assert "a" in plan
        assert "b" not in plan
        # b should be untouched
        assert list(result["b"]) == [10.0, 20.0, 30.0]


# ── Integration: label-encoded columns excluded from normalization ────────────


class TestLabelEncodedExclusion:
    def test_label_encoded_columns_not_normalized(self):
        """When used together, label-encoded columns must not be re-scaled."""
        from dataforge.transformers.encoding import Encoder

        df = pd.DataFrame(
            {
                "city": [f"city_{i}" for i in range(20)],
                "value": np.random.RandomState(42).normal(100, 15, 20),
            }
        )

        # Step 1: Encode (city gets label-encoded since nunique=20 > threshold=10)
        enc = Encoder(cardinality_threshold=10, verbose=False)
        encoded = enc.fit_transform(df)
        assert enc.get_encoding_plan()["city"]["method"] == "label"

        # Step 2: Capture pre-encode numeric cols, exclude label-encoded
        pre_encode_numeric = ["value"]
        label_encoded_cols = [
            col
            for col, info in enc.get_encoding_plan().items()
            if info["method"] == "label"
        ]
        norm_columns = [c for c in pre_encode_numeric if c not in label_encoded_cols]

        # Step 3: Normalize only the safe columns
        norm = Normalizer(columns=norm_columns, verbose=False)
        result = norm.fit_transform(encoded)

        # city should be integer-encoded but NOT scaled
        assert encoded["city"].equals(result["city"])
        # value should be scaled
        assert not df["value"].equals(result["value"])
