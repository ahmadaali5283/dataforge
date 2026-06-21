"""Missing value imputation transformer."""

from __future__ import annotations

import logging
from typing import Dict, List, Literal, Optional

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

logger = logging.getLogger(__name__)

Strategy = Literal["mean", "median", "mode", "knn"]


class MissingValueHandler:
    """Imputes missing values in a DataFrame using a specified strategy.

    Numeric columns support all four strategies. Categorical (object/string)
    columns always use mode regardless of the ``strategy`` parameter.

    Args:
        strategy: Imputation strategy — one of ``"mean"``, ``"median"``,
            ``"mode"``, or ``"knn"``.
        columns: Optional explicit list of columns to impute. Defaults to all
            columns that contain at least one missing value at fit time.

    Attributes:
        fill_values_: Dict mapping column name → fill value, populated after
            :meth:`fit` is called.

    Example:
        >>> handler = MissingValueHandler(strategy="median")
        >>> handler.fit(df)
        >>> cleaned = handler.transform(df)
    """

    def __init__(
        self,
        strategy: Strategy = "mean",
        columns: Optional[List[str]] = None,
    ) -> None:
        if strategy not in ("mean", "median", "mode", "knn"):
            raise ValueError(
                f"Invalid strategy '{strategy}'. "
                "Choose from 'mean', 'median', 'mode', 'knn'."
            )
        self.strategy = strategy
        self.columns = columns
        self.fill_values_: Optional[Dict[str, object]] = None
        self._knn_imputer: Optional[KNNImputer] = None
        self._numeric_cols_knn: Optional[List[str]] = None
        self._fitted: bool = False

    def fit(self, df: pd.DataFrame) -> "MissingValueHandler":
        """Compute and store imputation fill values from ``df``.

        Args:
            df: The input DataFrame to learn fill values from.

        Returns:
            self
        """
        cols = self.columns if self.columns is not None else df.columns.tolist()
        # Only impute columns that actually have nulls (or were explicitly named)
        if self.columns is None:
            cols = [c for c in cols if df[c].isna().any()]

        self.fill_values_ = {}

        if self.strategy == "knn":
            num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
            cat_cols = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]

            self._numeric_cols_knn = num_cols
            if num_cols:
                self._knn_imputer = KNNImputer()
                self._knn_imputer.fit(df[num_cols])

            # Categorical always fall back to mode
            for col in cat_cols:
                mode_vals = df[col].mode()
                self.fill_values_[col] = mode_vals.iloc[0] if not mode_vals.empty else None
        else:
            for col in cols:
                if pd.api.types.is_numeric_dtype(df[col]):
                    if self.strategy == "mean":
                        self.fill_values_[col] = df[col].mean()
                    elif self.strategy == "median":
                        self.fill_values_[col] = df[col].median()
                    elif self.strategy == "mode":
                        mode_vals = df[col].mode()
                        self.fill_values_[col] = mode_vals.iloc[0] if not mode_vals.empty else None
                else:
                    # Categorical always use mode
                    mode_vals = df[col].mode()
                    self.fill_values_[col] = mode_vals.iloc[0] if not mode_vals.empty else None

        self._fitted = True
        logger.debug("MissingValueHandler fitted. fill_values_=%s", self.fill_values_)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply stored fill values to impute missing data.

        Args:
            df: DataFrame to transform. Not mutated in place.

        Returns:
            A new DataFrame with missing values filled.

        Raises:
            ValueError: If :meth:`fit` has not been called first.
        """
        if not self._fitted:
            raise ValueError(
                "MissingValueHandler has not been fitted yet. "
                "Call .fit() before .transform()."
            )
        out = df.copy()

        if self.strategy == "knn" and self._knn_imputer is not None:
            num_cols = self._numeric_cols_knn or []
            if num_cols:
                imputed = self._knn_imputer.transform(out[num_cols])
                out[num_cols] = imputed

        # Fill categorical (and numeric when strategy != knn)
        for col, fill_val in (self.fill_values_ or {}).items():
            if col not in out.columns:
                logger.warning("Column '%s' not found in DataFrame during transform.", col)
                continue
            if fill_val is not None:
                out[col] = out[col].fillna(fill_val)

        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in a single call.

        Args:
            df: Input DataFrame.

        Returns:
            Transformed DataFrame with missing values imputed.
        """
        return self.fit(df).transform(df)
