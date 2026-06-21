"""Shared utility helpers for dataforge."""

from __future__ import annotations

import logging
from typing import List

import pandas as pd

logger = logging.getLogger(__name__)


def get_numeric_columns(df: pd.DataFrame) -> List[str]:
    """Return a list of numeric column names in ``df``.

    Args:
        df: Input DataFrame.

    Returns:
        List of column names with numeric dtypes.
    """
    return df.select_dtypes(include="number").columns.tolist()


def get_categorical_columns(df: pd.DataFrame) -> List[str]:
    """Return a list of non-numeric (categorical/object) column names.

    Args:
        df: Input DataFrame.

    Returns:
        List of column names with non-numeric dtypes.
    """
    return df.select_dtypes(exclude="number").columns.tolist()


def missing_percentage(df: pd.DataFrame) -> pd.Series:
    """Compute the percentage of missing values per column.

    Args:
        df: Input DataFrame.

    Returns:
        Series indexed by column name with values in the range [0, 100].
    """
    return (df.isna().mean() * 100).round(2)
