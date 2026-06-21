"""Tests for DuplicateHandler."""

import pandas as pd
import pytest

from dataforge.transformers.duplicates import DuplicateHandler


@pytest.fixture()
def df_exact_dupes():
    """DataFrame with two exact duplicate rows."""
    return pd.DataFrame(
        {
            "name": ["Alice", "Bob", "Alice", "Charlie"],
            "age": [30, 25, 30, 35],
        }
    )


@pytest.fixture()
def df_fuzzy_dupes():
    """DataFrame with near-duplicate name entries."""
    return pd.DataFrame(
        {
            "name": ["Alice Smith", "Alice Smyth", "Bob Jones", "Bob Jomes", "Carol White"],
            "score": [90, 91, 85, 84, 88],
        }
    )


# ── Exact deduplication ───────────────────────────────────────────────────────


class TestExactDedup:
    def test_exact_dupes_removed(self, df_exact_dupes):
        handler = DuplicateHandler(exact_first=True)
        result, removed = handler.transform(df_exact_dupes)
        assert removed == 1
        assert len(result) == 3

    def test_no_exact_dupes_unchanged(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        handler = DuplicateHandler()
        result, removed = handler.transform(df)
        assert removed == 0
        assert len(result) == 3

    def test_input_not_mutated(self, df_exact_dupes):
        original_len = len(df_exact_dupes)
        handler = DuplicateHandler()
        handler.transform(df_exact_dupes)
        assert len(df_exact_dupes) == original_len

    def test_exact_first_false_skips_exact(self, df_exact_dupes):
        handler = DuplicateHandler(exact_first=False)
        result, removed = handler.transform(df_exact_dupes)
        # Without exact dedup and without subset_columns for fuzzy, nothing is removed
        assert len(result) == len(df_exact_dupes)


# ── Fuzzy deduplication ───────────────────────────────────────────────────────


class TestFuzzyDedup:
    def test_near_dupes_removed(self, df_fuzzy_dupes):
        handler = DuplicateHandler(threshold=0.85, subset_columns=["name"])
        result, removed = handler.transform(df_fuzzy_dupes)
        # "Alice Smith"/"Alice Smyth" and "Bob Jones"/"Bob Jomes" are near-dupes
        assert removed >= 2
        assert len(result) <= 3

    def test_high_threshold_keeps_all(self, df_fuzzy_dupes):
        """Threshold of 1.0 (perfect match only) should not remove anything."""
        handler = DuplicateHandler(threshold=1.0, subset_columns=["name"])
        result, removed = handler.transform(df_fuzzy_dupes)
        assert removed == 0

    def test_returns_tuple(self, df_fuzzy_dupes):
        handler = DuplicateHandler(threshold=0.85, subset_columns=["name"])
        output = handler.transform(df_fuzzy_dupes)
        assert isinstance(output, tuple)
        assert len(output) == 2
        df_result, count = output
        assert isinstance(df_result, pd.DataFrame)
        assert isinstance(count, int)


# ── Edge cases ────────────────────────────────────────────────────────────────


class TestEdgeCases:
    def test_empty_dataframe(self):
        df = pd.DataFrame({"a": [], "b": []})
        handler = DuplicateHandler()
        result, removed = handler.transform(df)
        assert removed == 0
        assert result.empty

    def test_single_row(self):
        df = pd.DataFrame({"a": [1], "b": ["x"]})
        handler = DuplicateHandler()
        result, removed = handler.transform(df)
        assert removed == 0
        assert len(result) == 1

    def test_all_identical_rows(self):
        df = pd.DataFrame({"a": [5, 5, 5], "b": ["z", "z", "z"]})
        handler = DuplicateHandler(exact_first=True)
        result, removed = handler.transform(df)
        assert removed == 2
        assert len(result) == 1

    def test_invalid_threshold_raises(self):
        with pytest.raises(ValueError):
            DuplicateHandler(threshold=1.5)
