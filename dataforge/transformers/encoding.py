"""Auto-selecting categorical encoder.

Chooses one-hot or label encoding per column based on cardinality.

Trade-off documented here for transparency:
    * **One-hot encoding** creates a binary column for each unique category.
      This preserves the nominal (unordered) nature of the feature but can
      massively inflate dimensionality when cardinality is high (e.g. 500 unique
      city names → 500 new columns).
    * **Label (ordinal) encoding** maps each category to an integer, keeping a
      single column.  This avoids dimensionality blow-up but implicitly imposes
      an order on categories that may not exist, which can mislead tree-based
      models less but may confuse distance-based ones.

The ``cardinality_threshold`` parameter lets the user control where the
cut-off lies.  The default of 10 is a reasonable starting point for many
datasets.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


class Encoder:
    """Automatically encodes categorical columns using one-hot encoding for
    low-cardinality columns and label encoding for high-cardinality columns.

    For each categorical (``object`` / ``category`` dtype) column the encoder
    inspects the number of unique values (``nunique``) and picks:

    * ``nunique <= cardinality_threshold`` → **one-hot encoding**
      (via :func:`pandas.get_dummies`).
    * ``nunique >  cardinality_threshold`` → **label encoding**
      (via :class:`sklearn.preprocessing.LabelEncoder`).

    One-hot encoding a high-cardinality column (e.g. 500 unique city names)
    would explode the dataset into hundreds of new columns — label encoding
    avoids that blow-up at the cost of implying an ordering that may not
    exist.  This trade-off is managed by adjusting ``cardinality_threshold``.

    Parameters
    ----------
    cardinality_threshold : int
        Columns with unique value count ``<= threshold`` use one-hot encoding.
        Columns above this threshold use label encoding.
    columns : list of str, optional
        Specific columns to encode.  If ``None``, auto-detects all
        ``object`` / ``category`` dtype columns.
    verbose : bool
        If ``True``, logs which method was chosen per column and why.

    Attributes
    ----------
    encoding_plan_ : dict
        Per-column encoding decisions, populated after :meth:`fit`.

    Example
    -------
    >>> enc = Encoder(cardinality_threshold=5)
    >>> enc.fit(df)
    >>> df_encoded = enc.transform(df)
    >>> enc.get_encoding_plan()
    {'color': {'method': 'onehot', 'n_unique': 3},
     'city':  {'method': 'label',  'n_unique': 120}}
    """

    def __init__(
        self,
        cardinality_threshold: int = 10,
        columns: Optional[List[str]] = None,
        verbose: bool = True,
    ) -> None:
        self.cardinality_threshold = cardinality_threshold
        self.columns = columns
        self.verbose = verbose

        self.encoding_plan_: Optional[Dict[str, Dict[str, Any]]] = None
        self._fitted: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "Encoder":
        """Inspect each target column's cardinality and decide the encoding method.

        Stores per-column: chosen method, fitted encoder object, and (for
        one-hot) the resulting column names, in ``self.encoding_plan_``.

        Parameters
        ----------
        df : pd.DataFrame
            Training data used to learn encoding decisions.

        Returns
        -------
        self
        """
        target_cols = self._resolve_columns(df)
        self.encoding_plan_ = {}

        for col in target_cols:
            series = df[col]
            non_null = series.dropna()

            # Edge case: all-null column → skip
            if non_null.empty:
                logger.warning(
                    "Encoder: column '%s' is entirely null — skipping.", col
                )
                continue

            n_unique = int(non_null.nunique())

            # Edge case: single unique value → still encode, but warn
            if n_unique == 1:
                logger.warning(
                    "Encoder: column '%s' has only 1 unique value ('%s'). "
                    "One-hot encoding will produce a constant column with "
                    "low information value.",
                    col,
                    non_null.iloc[0],
                )

            if n_unique <= self.cardinality_threshold:
                method = "onehot"
                # Record the categories seen during fit
                categories = sorted(non_null.unique().astype(str).tolist())
                onehot_col_names = [f"{col}_{cat}" for cat in categories]

                plan_entry: Dict[str, Any] = {
                    "method": method,
                    "n_unique": n_unique,
                    "categories": categories,
                    "onehot_columns": onehot_col_names,
                }
            else:
                method = "label"
                le = LabelEncoder()
                le.fit(non_null.astype(str))
                plan_entry = {
                    "method": method,
                    "n_unique": n_unique,
                    "label_encoder": le,
                }

            self.encoding_plan_[col] = plan_entry

            if self.verbose:
                logger.info(
                    "Encoder: column '%s' → %s encoding (nunique=%d, "
                    "threshold=%d).",
                    col,
                    method,
                    n_unique,
                    self.cardinality_threshold,
                )

        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the encoding plan learned in :meth:`fit`.

        Returns a **new** DataFrame (does not mutate input).

        * One-hot encoded columns are named ``{original_col}_{category}``.
        * Label-encoded columns keep the original column name but become
          integer dtype.
        * Unseen categories at transform time are handled gracefully:
          ``-1`` for label encoding, all-zero row for one-hot.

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
                "Encoder has not been fitted yet. "
                "Call .fit() or .fit_transform() before .transform()."
            )

        out = df.copy()
        plan = self.encoding_plan_ or {}

        for col, entry in plan.items():
            if col not in out.columns:
                continue

            if entry["method"] == "onehot":
                out = self._apply_onehot(out, col, entry)
            else:
                out = self._apply_label(out, col, entry)

        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in a single call."""
        return self.fit(df).transform(df)

    def get_encoding_plan(self) -> Dict[str, Dict[str, Any]]:
        """Return the decision made per column.

        Returns
        -------
        dict
            Mapping of column name → ``{'method': ..., 'n_unique': ...}``.
            For label-encoded columns the fitted ``LabelEncoder`` is excluded
            from this view for readability.

        Raises
        ------
        ValueError
            If :meth:`fit` has not been called.
        """
        if not self._fitted or self.encoding_plan_ is None:
            raise ValueError(
                "Encoder has not been fitted yet. "
                "Call .fit() before .get_encoding_plan()."
            )
        # Return a clean, serialisable view (omit encoder objects)
        result: Dict[str, Dict[str, Any]] = {}
        for col, entry in self.encoding_plan_.items():
            result[col] = {
                "method": entry["method"],
                "n_unique": entry["n_unique"],
            }
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_columns(self, df: pd.DataFrame) -> List[str]:
        """Determine which columns to encode."""
        if self.columns is not None:
            return [c for c in self.columns if c in df.columns]
        return df.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()

    @staticmethod
    def _apply_onehot(
        df: pd.DataFrame, col: str, entry: Dict[str, Any]
    ) -> pd.DataFrame:
        """One-hot encode *col* according to the categories learned at fit."""
        categories = entry["categories"]
        onehot_col_names = entry["onehot_columns"]

        series_str = df[col].astype(str).where(df[col].notna(), other=None)

        for cat, oh_col in zip(categories, onehot_col_names):
            df[oh_col] = (series_str == cat).astype(int)

        # Unseen categories → already all-zero rows (no extra column created)
        df = df.drop(columns=[col])
        return df

    @staticmethod
    def _apply_label(
        df: pd.DataFrame, col: str, entry: Dict[str, Any]
    ) -> pd.DataFrame:
        """Label-encode *col*, mapping unseen categories to ``-1``."""
        le: LabelEncoder = entry["label_encoder"]
        known_classes = set(le.classes_)
        le_dict = dict(zip(le.classes_, le.transform(le.classes_)))

        series_str = df[col].astype(str).where(df[col].notna(), other=None)
        encoded = series_str.map(le_dict)

        # Unseen or null → -1
        null_mask = df[col].isna()
        unseen_mask = ~series_str.isin(known_classes) & ~null_mask
        encoded = encoded.fillna(-1).astype(int)

        if unseen_mask.any():
            logger.info(
                "Encoder: column '%s' has %d unseen categories at transform "
                "time — mapped to -1.",
                col,
                int(unseen_mask.sum()),
            )

        # Preserve NaN for original nulls
        encoded = encoded.where(~null_mask, other=-1)
        df[col] = encoded
        return df
