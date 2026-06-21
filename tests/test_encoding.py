"""Tests for the auto-selecting Encoder transformer."""

import pandas as pd
import pytest

from dataforge.transformers.encoding import Encoder


# ── Fixture ───────────────────────────────────────────────────────────────────


def _make_df():
    """DataFrame with a low-cardinality and a high-cardinality column."""
    low_card = ["red", "blue", "green"] * 10  # 3 unique values
    high_card = [f"city_{i}" for i in range(30)]  # 30 unique values → > 10 threshold
    return pd.DataFrame(
        {
            "color": low_card,
            "city": high_card,
            "value": range(30),
        }
    )


# ── Auto-selection tests ─────────────────────────────────────────────────────


class TestEncoderAutoSelection:
    def test_low_cardinality_gets_onehot(self):
        """Columns with nunique <= threshold should use one-hot encoding."""
        df = _make_df()
        enc = Encoder(cardinality_threshold=10, verbose=False)
        enc.fit(df)
        plan = enc.get_encoding_plan()
        assert plan["color"]["method"] == "onehot"
        assert plan["color"]["n_unique"] == 3

    def test_high_cardinality_gets_label(self):
        """Columns with nunique > threshold should use label encoding."""
        df = _make_df()
        enc = Encoder(cardinality_threshold=10, verbose=False)
        enc.fit(df)
        plan = enc.get_encoding_plan()
        assert plan["city"]["method"] == "label"
        assert plan["city"]["n_unique"] == 30

    def test_onehot_creates_expected_columns(self):
        """One-hot encoding should produce '{col}_{category}' columns."""
        df = _make_df()
        enc = Encoder(cardinality_threshold=10, verbose=False)
        result = enc.fit_transform(df)

        # Original column removed
        assert "color" not in result.columns
        # One-hot columns present
        assert "color_blue" in result.columns
        assert "color_green" in result.columns
        assert "color_red" in result.columns
        # Numeric column untouched
        assert "value" in result.columns

    def test_label_keeps_column_name(self):
        """Label encoding should keep the original column name as integer."""
        df = _make_df()
        enc = Encoder(cardinality_threshold=10, verbose=False)
        result = enc.fit_transform(df)

        assert "city" in result.columns
        # Should be integer-encoded
        assert result["city"].dtype in (int, "int64", "int32")
        # All values should be non-negative (valid labels)
        assert (result["city"] >= 0).all()


# ── Unseen category at transform time ────────────────────────────────────────


class TestEncoderUnseenCategories:
    def test_unseen_label_maps_to_minus_one(self):
        """Unseen categories during transform should map to -1 for label encoding."""
        df_train = pd.DataFrame({"city": [f"city_{i}" for i in range(20)]})
        df_test = pd.DataFrame({"city": ["city_0", "UNKNOWN_CITY", "city_1"]})

        enc = Encoder(cardinality_threshold=5, verbose=False)
        enc.fit(df_train)
        result = enc.transform(df_test)

        # UNKNOWN_CITY → -1
        assert result.loc[1, "city"] == -1
        # Known cities should have valid non-negative labels
        assert result.loc[0, "city"] >= 0
        assert result.loc[2, "city"] >= 0

    def test_unseen_onehot_maps_to_all_zeros(self):
        """Unseen categories during one-hot transform produce all-zero rows."""
        df_train = pd.DataFrame({"color": ["red", "blue", "green"]})
        df_test = pd.DataFrame({"color": ["red", "yellow"]})

        enc = Encoder(cardinality_threshold=10, verbose=False)
        enc.fit(df_train)
        result = enc.transform(df_test)

        # "red" → color_red=1, others=0
        assert result.loc[0, "color_red"] == 1
        assert result.loc[0, "color_blue"] == 0
        # "yellow" (unseen) → all zeros
        assert result.loc[1, "color_red"] == 0
        assert result.loc[1, "color_blue"] == 0
        assert result.loc[1, "color_green"] == 0


# ── Edge cases ────────────────────────────────────────────────────────────────


class TestEncoderEdgeCases:
    def test_transform_before_fit_raises(self):
        """Calling transform() before fit() must raise ValueError."""
        enc = Encoder(verbose=False)
        with pytest.raises(ValueError, match="not been fitted"):
            enc.transform(pd.DataFrame({"a": ["x", "y"]}))

    def test_single_unique_value(self):
        """Column with 1 unique value should still encode without crashing."""
        df = pd.DataFrame({"status": ["active"] * 10, "val": range(10)})
        enc = Encoder(cardinality_threshold=10, verbose=False)
        result = enc.fit_transform(df)

        assert "status_active" in result.columns
        assert (result["status_active"] == 1).all()

    def test_all_null_column_skipped(self):
        """All-null categorical column should be skipped, not crash."""
        df = pd.DataFrame(
            {"cat": pd.Series([None, None, None], dtype="object"), "val": [1, 2, 3]}
        )
        enc = Encoder(verbose=False)
        result = enc.fit_transform(df)

        # Column should remain untouched
        assert "cat" in result.columns
        plan = enc.get_encoding_plan()
        assert "cat" not in plan

    def test_does_not_mutate_input(self):
        """Encoder.transform() must return a copy, not mutate input."""
        df = _make_df()
        original_cols = list(df.columns)
        enc = Encoder(verbose=False)
        enc.fit_transform(df)
        assert list(df.columns) == original_cols

    def test_explicit_columns_parameter(self):
        """Only columns in the `columns` parameter should be encoded."""
        df = _make_df()
        enc = Encoder(columns=["color"], cardinality_threshold=10, verbose=False)
        result = enc.fit_transform(df)

        # color should be one-hot encoded
        assert "color_red" in result.columns
        # city should NOT be encoded (not in columns list)
        assert "city" in result.columns
        assert not pd.api.types.is_numeric_dtype(result["city"])
