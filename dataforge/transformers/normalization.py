"""Auto-selecting numeric normalizer/scaler.

Chooses ``RobustScaler`` for skewed or outlier-heavy columns and
``StandardScaler`` (or ``MinMaxScaler``) for well-behaved distributions.

Design notes
------------
* **StandardScaler** (mean=0, std=1) is the default for the "normal" case
  because it is generally preferred by most downstream ML algorithms
  (linear models, SVMs, neural networks).  ``MinMaxScaler`` is offered as
  an alternative via ``default_scaler='minmax'`` for cases where bounded
  [0, 1] output is desirable (e.g. image pixel features, algorithms that
  expect bounded input).
* **RobustScaler** uses the median and IQR, making it resistant to
  outliers.  It is selected automatically when the column is either
  highly skewed or has a notable proportion of outlier values.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import skew as scipy_skew
from sklearn.preprocessing import (
    MinMaxScaler,
    RobustScaler,
    StandardScaler,
)

logger = logging.getLogger(__name__)


class Normalizer:
    """Automatically scales numeric columns, choosing ``RobustScaler`` for
    skewed or outlier-heavy columns, and ``StandardScaler`` (or
    ``MinMaxScaler``, per ``default_scaler``) otherwise.

    Decision rule per column:

    1. Compute absolute skewness via :func:`scipy.stats.skew`.
    2. Compute outlier proportion using the IQR fence rule
       (values outside ``Q1 − 1.5·IQR`` to ``Q3 + 1.5·IQR``).
    3. If ``abs(skewness) > skew_threshold`` **OR** ``outlier_proportion >
       outlier_threshold`` → ``RobustScaler``.
    4. Else → ``StandardScaler`` (or ``MinMaxScaler``).

    Parameters
    ----------
    skew_threshold : float
        Absolute skewness above this triggers ``RobustScaler``.
    outlier_threshold : float
        Proportion of values flagged as outliers (IQR rule) above this
        triggers ``RobustScaler``, even if skew is low.
    columns : list of str, optional
        Specific numeric columns to scale.  If ``None``, auto-detects all
        numeric dtype columns.
    default_scaler : str
        Which scaler to use when a column is **not** flagged as
        skewed/outlier-heavy.  ``"standard"`` or ``"minmax"``.
    verbose : bool
        If ``True``, logs which scaler was chosen per column and why
        (skew value, outlier %).

    Attributes
    ----------
    scaling_plan_ : dict
        Per-column scaling decisions and diagnostics, populated after
        :meth:`fit`.

    Example
    -------
    >>> norm = Normalizer(skew_threshold=1.0, outlier_threshold=0.05)
    >>> norm.fit(df)
    >>> df_scaled = norm.transform(df)
    >>> norm.get_scaling_plan()
    {'price': {'method': 'robust', 'skew': 2.3, 'outlier_pct': 0.08},
     'age':   {'method': 'standard', 'skew': 0.2, 'outlier_pct': 0.01}}
    """

    def __init__(
        self,
        skew_threshold: float = 1.0,
        outlier_threshold: float = 0.05,
        columns: Optional[List[str]] = None,
        default_scaler: str = "standard",
        verbose: bool = True,
    ) -> None:
        if default_scaler not in ("standard", "minmax"):
            raise ValueError(
                f"Invalid default_scaler '{default_scaler}'. "
                "Choose 'standard' or 'minmax'."
            )

        self.skew_threshold = skew_threshold
        self.outlier_threshold = outlier_threshold
        self.columns = columns
        self.default_scaler = default_scaler
        self.verbose = verbose

        self.scaling_plan_: Optional[Dict[str, Dict[str, Any]]] = None
        self._fitted: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "Normalizer":
        """Compute skewness and outlier proportion per column, select and
        fit the appropriate scaler.

        Parameters
        ----------
        df : pd.DataFrame
            Training data used to learn scaling parameters.

        Returns
        -------
        self
        """
        target_cols = self._resolve_columns(df)
        self.scaling_plan_ = {}

        for col in target_cols:
            series = df[col].dropna()

            # Edge case: all values missing → skip
            if series.empty:
                logger.warning(
                    "Normalizer: column '%s' is entirely null — skipping.", col
                )
                continue

            # Edge case: zero variance → skip (scalers would divide by ~0)
            if series.std() == 0 or series.nunique() == 1:
                logger.warning(
                    "Normalizer: column '%s' has zero variance — skipping "
                    "scaling to avoid division by zero.",
                    col,
                )
                continue

            # 1. Skewness
            col_skew = float(scipy_skew(series, nan_policy="omit"))

            # 2. Outlier proportion (IQR rule)
            q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
            iqr = q3 - q1
            lower_fence = q1 - 1.5 * iqr
            upper_fence = q3 + 1.5 * iqr
            outlier_count = int(
                ((series < lower_fence) | (series > upper_fence)).sum()
            )
            outlier_pct = outlier_count / len(series) if len(series) > 0 else 0.0

            # 3. Decision rule
            if (
                abs(col_skew) > self.skew_threshold
                or outlier_pct > self.outlier_threshold
            ):
                method = "robust"
                scaler = RobustScaler()
            else:
                method = self.default_scaler
                if method == "standard":
                    scaler = StandardScaler()
                else:
                    scaler = MinMaxScaler()

            # Fit the scaler on the column (reshape to 2-D)
            scaler.fit(series.values.reshape(-1, 1))

            self.scaling_plan_[col] = {
                "method": method,
                "skew": round(col_skew, 4),
                "outlier_pct": round(outlier_pct, 4),
                "scaler": scaler,
            }

            if self.verbose:
                logger.info(
                    "Normalizer: column '%s' → %s (skew=%.4f, outlier_pct=%.4f, "
                    "skew_thresh=%.2f, outlier_thresh=%.2f).",
                    col,
                    method,
                    col_skew,
                    outlier_pct,
                    self.skew_threshold,
                    self.outlier_threshold,
                )

        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply each column's fitted scaler.

        Columns not in the fitted plan are left untouched.

        Parameters
        ----------
        df : pd.DataFrame
            Data to transform.

        Returns
        -------
        pd.DataFrame

        Raises
        ------
        ValueError
            If :meth:`fit` has not been called.
        """
        if not self._fitted:
            raise ValueError(
                "Normalizer has not been fitted yet. "
                "Call .fit() or .fit_transform() before .transform()."
            )

        out = df.copy()
        plan = self.scaling_plan_ or {}

        for col, entry in plan.items():
            if col not in out.columns:
                continue
            scaler = entry["scaler"]
            values = out[col].values.astype(float).reshape(-1, 1)

            # Preserve NaN positions
            nan_mask = np.isnan(values.ravel())
            if nan_mask.all():
                continue

            scaled = scaler.transform(values)
            result = scaled.ravel()
            result[nan_mask] = np.nan
            out[col] = result

        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in a single call."""
        return self.fit(df).transform(df)

    def get_scaling_plan(self) -> Dict[str, Dict[str, Any]]:
        """Return the decision made per column.

        Returns
        -------
        dict
            Mapping of column name → ``{'method': ..., 'skew': ...,
            'outlier_pct': ...}``.  Fitted scaler objects are excluded for
            readability.

        Raises
        ------
        ValueError
            If :meth:`fit` has not been called.
        """
        if not self._fitted or self.scaling_plan_ is None:
            raise ValueError(
                "Normalizer has not been fitted yet. "
                "Call .fit() before .get_scaling_plan()."
            )
        result: Dict[str, Dict[str, Any]] = {}
        for col, entry in self.scaling_plan_.items():
            result[col] = {
                "method": entry["method"],
                "skew": entry["skew"],
                "outlier_pct": entry["outlier_pct"],
            }
        return result

    def inverse_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Reverse scaling using the fitted scalers.

        Needed when downstream predictions must be converted back to the
        original scale.

        Parameters
        ----------
        df : pd.DataFrame
            Scaled data to invert.

        Returns
        -------
        pd.DataFrame

        Raises
        ------
        ValueError
            If :meth:`fit` has not been called.
        """
        if not self._fitted:
            raise ValueError(
                "Normalizer has not been fitted yet. "
                "Call .fit() before .inverse_transform()."
            )

        out = df.copy()
        plan = self.scaling_plan_ or {}

        for col, entry in plan.items():
            if col not in out.columns:
                continue
            scaler = entry["scaler"]
            values = out[col].values.astype(float).reshape(-1, 1)

            nan_mask = np.isnan(values.ravel())
            if nan_mask.all():
                continue

            inversed = scaler.inverse_transform(values)
            result = inversed.ravel()
            result[nan_mask] = np.nan
            out[col] = result

        return out

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_columns(self, df: pd.DataFrame) -> List[str]:
        """Determine which columns to scale."""
        if self.columns is not None:
            return [c for c in self.columns if c in df.columns]
        return df.select_dtypes(include=["number"]).columns.tolist()
