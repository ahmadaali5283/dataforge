"""Tests for FormatNormalizer."""

import math

import numpy as np
import pandas as pd
import pytest

from dataforge.transformers.formatting import FormatNormalizer


@pytest.fixture()
def currency_df():
    return pd.DataFrame(
        {
            "price": ["$1,200", "1200 USD", "Rs. 1200", "€500", "not_a_number", None],
        }
    )


@pytest.fixture()
def date_df():
    return pd.DataFrame(
        {
            "created_at": [
                "2023-01-15",
                "15/02/2023",
                "March 3, 2023",
                "invalid_date",
                None,
            ]
        }
    )


# ── Currency normalization ─────────────────────────────────────────────────────


class TestCurrencyNormalization:
    def test_dollar_sign_stripped(self):
        df = pd.DataFrame({"price": ["$1,200"]})
        normalizer = FormatNormalizer(currency_columns=["price"])
        result = normalizer.transform(df)
        assert result["price"].iloc[0] == pytest.approx(1200.0)

    def test_usd_suffix_stripped(self):
        df = pd.DataFrame({"price": ["1200 USD"]})
        normalizer = FormatNormalizer(currency_columns=["price"])
        result = normalizer.transform(df)
        assert result["price"].iloc[0] == pytest.approx(1200.0)

    def test_rs_prefix_stripped(self):
        df = pd.DataFrame({"price": ["Rs. 1200"]})
        normalizer = FormatNormalizer(currency_columns=["price"])
        result = normalizer.transform(df)
        assert result["price"].iloc[0] == pytest.approx(1200.0)

    def test_euro_sign_stripped(self):
        df = pd.DataFrame({"price": ["€500"]})
        normalizer = FormatNormalizer(currency_columns=["price"])
        result = normalizer.transform(df)
        assert result["price"].iloc[0] == pytest.approx(500.0)

    def test_invalid_value_becomes_nan(self, currency_df):
        normalizer = FormatNormalizer(currency_columns=["price"])
        result = normalizer.transform(currency_df)
        assert pd.isna(result["price"].iloc[4])  # "not_a_number"

    def test_null_stays_nan(self, currency_df):
        normalizer = FormatNormalizer(currency_columns=["price"])
        result = normalizer.transform(currency_df)
        assert pd.isna(result["price"].iloc[5])  # None

    def test_no_crash_on_malformed(self, currency_df):
        """Pipeline must not crash even with bad values."""
        normalizer = FormatNormalizer(currency_columns=["price"])
        result = normalizer.transform(currency_df)  # should not raise
        assert isinstance(result, pd.DataFrame)

    def test_input_not_mutated(self, currency_df):
        original = currency_df["price"].tolist()
        normalizer = FormatNormalizer(currency_columns=["price"])
        normalizer.transform(currency_df)
        assert currency_df["price"].tolist() == original


# ── Date normalization ─────────────────────────────────────────────────────────


class TestDateNormalization:
    def test_iso_date_parsed(self):
        df = pd.DataFrame({"d": ["2023-01-15"]})
        normalizer = FormatNormalizer(date_columns=["d"])
        result = normalizer.transform(df)
        assert pd.notna(result["d"].iloc[0])

    def test_invalid_date_becomes_nat(self, date_df):
        normalizer = FormatNormalizer(date_columns=["created_at"])
        result = normalizer.transform(date_df)
        assert pd.isna(result["created_at"].iloc[3])  # "invalid_date"

    def test_null_stays_nat(self, date_df):
        normalizer = FormatNormalizer(date_columns=["created_at"])
        result = normalizer.transform(date_df)
        assert pd.isna(result["created_at"].iloc[4])  # None

    def test_output_dtype_is_datetime(self):
        df = pd.DataFrame({"d": ["2023-01-01", "2023-06-15"]})
        normalizer = FormatNormalizer(date_columns=["d"])
        result = normalizer.transform(df)
        assert pd.api.types.is_datetime64_any_dtype(result["d"])


# ── Edge cases ────────────────────────────────────────────────────────────────


class TestEdgeCases:
    def test_missing_column_skipped_gracefully(self):
        df = pd.DataFrame({"other": [1, 2, 3]})
        normalizer = FormatNormalizer(currency_columns=["nonexistent"])
        result = normalizer.transform(df)  # should not raise
        assert "nonexistent" not in result.columns

    def test_empty_dataframe(self):
        df = pd.DataFrame({"price": pd.Series([], dtype=str)})
        normalizer = FormatNormalizer(currency_columns=["price"])
        result = normalizer.transform(df)
        assert result.empty

    def test_already_numeric_column(self):
        df = pd.DataFrame({"price": [100.0, 200.0, 300.0]})
        normalizer = FormatNormalizer(currency_columns=["price"])
        result = normalizer.transform(df)
        assert result["price"].tolist() == pytest.approx([100.0, 200.0, 300.0])
