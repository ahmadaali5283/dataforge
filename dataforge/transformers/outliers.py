"""Outlier detection and handling transformer."""

from __future__ import annotations

import logging
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

Method = Literal["iqr", "zscore"]
Action = Literal["cap", "remove", "flag"]


class OutlierHandler:
    """Detects and handles outliers in numeric columns.

    Args:
        method: Detection method — ``"iqr"`` (Tukey fences) or
            ``"zscore"`` (mean ± 3 std).
        action: What to do with detected outliers — ``"cap"`` (clip to
            bounds), ``"remove"`` (drop rows), or ``"flag"`` (add a boolean
            ``{col}_is_outlier`` column without modifying values).
        columns: Optional explicit list of numeric columns to inspect.
            Defaults to all numeric columns in the DataFrame.

    Attributes:
        bounds_: Dict mapping column name → ``(lower, upper)`` tuple,
            populated after :meth:`fit` is called.

    Example:
        >>> handler = OutlierHandler(method="iqr", action="cap")
        >>> handler.fit(df)
        >>> cleaned = handler.transform(df)
    """

    def __init__(
        self,
        method: Method = "iqr",
        action: Action = "cap",
        columns: Optional[List[str]] = None,
    ) -> None:
        if method not in ("iqr", "zscore"):
            raise ValueError(f"Invalid method '{method}'. Choose 'iqr' or 'zscore'.")
        if action not in ("cap", "remove", "flag"):
            raise ValueError(f"Invalid action '{action}'. Choose 'cap', 'remove', or 'flag'.")

        self.method = method
        self.action = action
        self.columns = columns
        self.bounds_: Optional[Dict[str, Tuple[float, float]]] = None
        self._fitted: bool = False

    def fit(self, df: pd.DataFrame) -> "OutlierHandler":
        """Compute outlier bounds from ``df``.

        IQR method: lower = Q1 − 1.5 × IQR, upper = Q3 + 1.5 × IQR.
        Z-score method: lower = mean − 3 × std, upper = mean + 3 × std.

        Args:
            df: Input DataFrame to compute bounds from.

        Returns:
            self
        """
        if self.columns is not None:
            cols = [c for c in self.columns if pd.api.types.is_numeric_dtype(df[c])]
        else:
            cols = df.select_dtypes(include="number").columns.tolist()

        self.bounds_ = {}
        for col in cols:
            series = df[col].dropna()
            if series.empty:
                logger.warning("Column '%s' has no non-null values; skipping.", col)
                continue

            if self.method == "iqr":
                q1, q3 = series.quantile(0.25), series.quantile(0.75)
                iqr = q3 - q1
                lower = float(q1 - 1.5 * iqr)
                upper = float(q3 + 1.5 * iqr)
            else:  # zscore
                mean, std = series.mean(), series.std()
                lower = float(mean - 3 * std)
                upper = float(mean + 3 * std)

            self.bounds_[col] = (lower, upper)
            logger.debug("OutlierHandler: col='%s' bounds=(%.4f, %.4f)", col, lower, upper)

        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply outlier handling according to the configured action.

        Args:
            df: DataFrame to transform. Not mutated in place.

        Returns:
            Transformed DataFrame.

        Raises:
            ValueError: If :meth:`fit` has not been called first.
        """
        if not self._fitted:
            raise ValueError(
                "OutlierHandler has not been fitted yet. "
                "Call .fit() before .transform()."
            )
        out = df.copy()
        bounds = self.bounds_ or {}

        if self.action == "cap":
            for col, (lower, upper) in bounds.items():
                if col in out.columns:
                    out[col] = out[col].clip(lower=lower, upper=upper)

        elif self.action == "remove":
            mask = pd.Series([False] * len(out), index=out.index)
            for col, (lower, upper) in bounds.items():
                if col in out.columns:
                    mask |= out[col].notna() & ((out[col] < lower) | (out[col] > upper))
            out = out[~mask].reset_index(drop=True)

        elif self.action == "flag":
            for col, (lower, upper) in bounds.items():
                if col in out.columns:
                    out[f"{col}_is_outlier"] = out[col].notna() & (
                        (out[col] < lower) | (out[col] > upper)
                    )

        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in a single call.

        Args:
            df: Input DataFrame.

        Returns:
            Transformed DataFrame.
        """
        return self.fit(df).transform(df)
