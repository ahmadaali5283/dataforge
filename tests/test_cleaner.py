"""End-to-end tests for DataCleaner orchestrator."""

import numpy as np
import pandas as pd
import pytest

from dataforge import DataCleaner


def make_messy_df() -> pd.DataFrame:
    """Build a small synthetic messy DataFrame inline for testing."""
    return pd.DataFrame(
        {
            "age": [25.0, np.nan, 30.0, 1000.0, 28.0, 25.0],  # 1000 is outlier
            "salary": [50000.0, 60000.0, np.nan, 55000.0, 62000.0, 50000.0],
            "price": ["$1,200", "$800", "Rs. 500", "1500 USD", None, "$1,200"],
            "join_date": ["2020-01-01", "2021-06-15", "invalid", None, "2019-03-22", "2020-01-01"],
            "category": ["Engineering", "  MARKETING ", "engineering", "Sales", "HR", "Engineering"],
            # Row 5 is a near-duplicate of row 0 (same age/salary/category)
        }
    )


@pytest.fixture()
def messy_df():
    return make_messy_df()


# ── Initialization ────────────────────────────────────────────────────────────


class TestDataCleanerInit:
    def test_instantiates_with_defaults(self):
        cleaner = DataCleaner()
        assert cleaner is not None

    def test_instantiates_with_all_params(self):
        cleaner = DataCleaner(
            missing_strategy="median",
            outlier_method="zscore",
            outlier_action="flag",
            dedup_threshold=0.8,
            currency_columns=["price"],
            date_columns=["join_date"],
        )
        assert cleaner is not None


# ── fit / transform / fit_transform ─────────────────────────────────────────


class TestFitTransform:
    def test_fit_transform_returns_dataframe(self, messy_df):
        cleaner = DataCleaner(
            currency_columns=["price"],
            date_columns=["join_date"],
        )
        result = cleaner.fit_transform(messy_df)
        assert isinstance(result, pd.DataFrame)

    def test_rows_reduced_or_equal(self, messy_df):
        cleaner = DataCleaner(currency_columns=["price"], date_columns=["join_date"])
        result = cleaner.fit_transform(messy_df)
        assert len(result) <= len(messy_df)

    def test_missing_values_reduced(self, messy_df):
        cleaner = DataCleaner(
            missing_strategy="mean",
            currency_columns=["price"],
            date_columns=["join_date"],
        )
        result = cleaner.fit_transform(messy_df)
        before = messy_df[["age", "salary"]].isna().sum().sum()
        after = result[["age", "salary"]].isna().sum().sum()
        assert after <= before

    def test_input_not_mutated(self, messy_df):
        original_nulls = messy_df.isna().sum().sum()
        cleaner = DataCleaner(currency_columns=["price"], date_columns=["join_date"])
        cleaner.fit_transform(messy_df)
        assert messy_df.isna().sum().sum() == original_nulls

    def test_transform_before_fit_raises(self, messy_df):
        cleaner = DataCleaner()
        with pytest.raises(ValueError, match="not been fitted"):
            cleaner.transform(messy_df)

    def test_price_column_is_numeric_after_transform(self, messy_df):
        cleaner = DataCleaner(currency_columns=["price"])
        result = cleaner.fit_transform(messy_df)
        assert pd.api.types.is_numeric_dtype(result["price"])

    def test_join_date_is_datetime_after_transform(self, messy_df):
        cleaner = DataCleaner(date_columns=["join_date"])
        result = cleaner.fit_transform(messy_df)
        assert pd.api.types.is_datetime64_any_dtype(result["join_date"])


# ── report() ──────────────────────────────────────────────────────────────────


class TestReport:
    def test_report_returns_dict(self, messy_df):
        cleaner = DataCleaner(currency_columns=["price"], date_columns=["join_date"])
        cleaner.fit_transform(messy_df)
        report = cleaner.report()
        assert isinstance(report, dict)

    def test_report_keys_present(self, messy_df):
        cleaner = DataCleaner()
        cleaner.fit_transform(messy_df)
        report = cleaner.report()
        expected_keys = {
            "missing_before",
            "missing_after",
            "rows_before",
            "rows_after",
            "duplicates_removed",
            "outliers_handled",
        }
        assert expected_keys.issubset(report.keys())

    def test_report_rows_before_matches_input(self, messy_df):
        cleaner = DataCleaner()
        cleaner.fit_transform(messy_df)
        assert cleaner.report()["rows_before"] == len(messy_df)

    def test_report_missing_after_less_than_or_equal_before(self, messy_df):
        cleaner = DataCleaner(
            missing_strategy="mean",
            currency_columns=["price"],
            date_columns=["join_date"],
        )
        cleaner.fit_transform(messy_df)
        r = cleaner.report()
        assert r["missing_after"] <= r["missing_before"]

    def test_report_before_fit_raises(self):
        cleaner = DataCleaner()
        with pytest.raises(ValueError):
            cleaner.report()


# ── Orchestration separation of concerns ──────────────────────────────────────


class TestOrchestration:
    def test_cleaner_has_no_cleaning_logic(self):
        """DataCleaner must delegate; it should not define cleaning methods itself."""
        import inspect
        from dataforge.cleaner import DataCleaner as DC

        src = inspect.getsource(DC)
        # Ensure cleaner doesn't call fillna/clip/drop_duplicates directly
        forbidden = ["fillna", "clip(", "drop_duplicates", "fuzz.ratio", "KNNImputer"]
        for keyword in forbidden:
            assert keyword not in src, (
                f"DataCleaner contains cleaning logic ('{keyword}'). "
                "It must delegate to handlers only."
            )

    def test_pipeline_order_currency_parsed_before_imputation(self):
        """If currency is parsed first, the price column is numeric and can be imputed."""
        df = pd.DataFrame(
            {
                "price": ["$100", None, "$200"],
            }
        )
        cleaner = DataCleaner(
            missing_strategy="mean",
            currency_columns=["price"],
        )
        result = cleaner.fit_transform(df)
        # After normalization, None becomes NaN in a numeric column → mean-imputed
        assert pd.api.types.is_numeric_dtype(result["price"])
        assert result["price"].isna().sum() == 0
