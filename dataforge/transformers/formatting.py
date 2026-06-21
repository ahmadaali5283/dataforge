"""Format normalization transformer for currency and date columns."""

from __future__ import annotations

import logging
import re
from typing import List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Regex that strips common currency symbols and thousands separators
# Handles: $, Rs., INR, USD, EUR, GBP, and commas
_CURRENCY_RE = re.compile(
    r"""
    ^\s*                                    # leading whitespace
    (?:[£€₹$¥]|Rs\.?|INR|USD|EUR|GBP)\s*  # optional prefix symbol
    |                                       # OR
    \s*(?:USD|EUR|GBP|INR)\s*$             # optional suffix code
    """,
    re.VERBOSE | re.IGNORECASE,
)
_THOUSANDS_RE = re.compile(r"[,_]")


class FormatNormalizer:
    """Normalizes currency and date columns into machine-friendly types.

    Currency columns are stripped of symbols/codes and converted to ``float``.
    Date columns are parsed with :func:`pandas.to_datetime` using format
    inference; unparseable values become ``NaT``/``NaN``.

    Failed individual values never crash the pipeline — they become ``NaN``
    and a count is logged at ``WARNING`` level.

    Args:
        currency_columns: List of column names containing currency strings.
        date_columns: List of column names containing date strings.

    Example:
        >>> normalizer = FormatNormalizer(
        ...     currency_columns=["price"],
        ...     date_columns=["created_at"],
        ... )
        >>> cleaned = normalizer.transform(df)
    """

    def __init__(
        self,
        currency_columns: Optional[List[str]] = None,
        date_columns: Optional[List[str]] = None,
    ) -> None:
        self.currency_columns = currency_columns or []
        self.date_columns = date_columns or []

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply currency and date normalization.

        Args:
            df: Input DataFrame. Not mutated in place.

        Returns:
            Transformed DataFrame with normalized columns.
        """
        out = df.copy()

        for col in self.currency_columns:
            if col not in out.columns:
                logger.warning("Currency column '%s' not found; skipping.", col)
                continue
            out[col] = out[col].apply(self._parse_currency)
            failed = out[col].isna().sum()
            if failed > 0:
                logger.warning(
                    "Currency column '%s': %d value(s) failed to parse and became NaN.",
                    col,
                    failed,
                )

        for col in self.date_columns:
            if col not in out.columns:
                logger.warning("Date column '%s' not found; skipping.", col)
                continue
            before_nulls = out[col].isna().sum()
            out[col] = pd.to_datetime(out[col], errors="coerce", format="mixed", dayfirst=False)
            after_nulls = out[col].isna().sum()
            new_failures = after_nulls - before_nulls
            if new_failures > 0:
                logger.warning(
                    "Date column '%s': %d value(s) failed to parse and became NaT.",
                    col,
                    new_failures,
                )

        return out

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_currency(value: object) -> Optional[float]:
        """Strip currency symbols and convert a single value to float.

        Args:
            value: Raw currency string (or already-numeric value).

        Returns:
            Parsed float, or ``None`` if parsing fails.
        """
        if pd.isna(value):
            return None
        if isinstance(value, (int, float)):
            return float(value)

        text = str(value).strip()
        # Remove prefix/suffix symbols and currency codes
        text = _CURRENCY_RE.sub("", text).strip()
        # Remove thousands separators
        text = _THOUSANDS_RE.sub("", text).strip()

        try:
            return float(text)
        except ValueError:
            logger.debug("_parse_currency: could not convert '%s' to float.", text)
            return None
