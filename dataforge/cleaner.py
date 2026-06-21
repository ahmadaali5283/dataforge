"""DataCleaner orchestrator — delegates all cleaning to specialized handlers."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Literal, Optional

import pandas as pd

from dataforge.transformers.duplicates import DuplicateHandler
from dataforge.transformers.formatting import FormatNormalizer
from dataforge.transformers.missing_values import MissingValueHandler
from dataforge.transformers.outliers import OutlierHandler
from dataforge.transformers.encoding import Encoder
from dataforge.transformers.normalization import Normalizer

logger = logging.getLogger(__name__)


class DataCleaner:
    """Scikit-learn-style orchestrator that coordinates cleaning handlers.

    The cleaning pipeline runs in this fixed order:

    1. :class:`~dataforge.transformers.formatting.FormatNormalizer` — parse
       currency and date strings so downstream numeric detection works correctly.
    2. :class:`~dataforge.transformers.missing_values.MissingValueHandler` —
       impute missing values.
    3. :class:`~dataforge.transformers.outliers.OutlierHandler` — detect and
       handle outliers.
    4. :class:`~dataforge.transformers.duplicates.DuplicateHandler` — remove
       exact and near-duplicate rows.
    5. :class:`~dataforge.transformers.encoding.Encoder` — auto-encode
       categorical features (opt-in).
    6. :class:`~dataforge.transformers.normalization.Normalizer` — auto-scale
       numeric features (opt-in).

    Steps 5 and 6 are **opt-in** (``encode=False``, ``normalize=False`` by
    default).  Many users want clean tabular data without ML-ready
    encoding (e.g. for a BI dashboard or report), so these steps only run
    when explicitly requested.

    **Pipeline ordering rationale** (documented here and enforced in code):

    * Encoding and normalization run **last**, after the data is already
      clean — otherwise you'd be one-hot encoding or scaling values that
      still contain missing data, unhandled outliers, or duplicate rows.
    * Encoding runs **before** normalization because one-hot encoded
      columns are binary (0/1) and must NOT be scaled.  The
      ``Normalizer`` only targets columns that were **already numeric
      before encoding** — label-encoded integer columns are explicitly
      excluded using ``Encoder.get_encoding_plan()`` to avoid mistakenly
      re-scaling ordinal integers.

    ``DataCleaner`` contains **no cleaning logic itself** — it only
    instantiates and orchestrates the handler objects.

    Args:
        missing_strategy: Strategy for :class:`MissingValueHandler`. One of
            ``"mean"``, ``"median"``, ``"mode"``, ``"knn"``. Default ``"mean"``.
        missing_columns: Columns to impute. Defaults to all columns with nulls.
        outlier_method: Detection method for :class:`OutlierHandler`. One of
            ``"iqr"`` or ``"zscore"``. Default ``"iqr"``.
        outlier_action: Action for detected outliers. One of ``"cap"``,
            ``"remove"``, or ``"flag"``. Default ``"cap"``.
        outlier_columns: Columns to inspect for outliers.
        dedup_threshold: Fuzzy similarity threshold in ``[0, 1]``. Default ``0.9``.
        dedup_subset_columns: Text columns to use for near-duplicate detection.
        dedup_exact_first: Whether to perform exact dedup before fuzzy. Default ``True``.
        currency_columns: Columns containing currency strings to normalize.
        date_columns: Columns containing date strings to parse.
        encode: If ``True``, run the :class:`Encoder` step.
            Default ``False`` (opt-in).
        cardinality_threshold: Cardinality cut-off for auto-selecting
            one-hot vs label encoding. Default ``10``.
        normalize: If ``True``, run the :class:`Normalizer` step.
            Default ``False`` (opt-in).
        skew_threshold: Absolute skewness above this triggers
            ``RobustScaler``. Default ``1.0``.
        outlier_threshold_norm: Proportion of outliers above this triggers
            ``RobustScaler``, distinct from ``OutlierHandler``'s own
            parameter. Default ``0.05``.
        default_scaler: Fallback scaler when a column is not
            skewed/outlier-heavy. ``"standard"`` or ``"minmax"``.
            Default ``"standard"``.
        verbose: If ``True``, set logging level to ``DEBUG`` on the package
            logger. Default ``False``.

    Example:
        >>> cleaner = DataCleaner(
        ...     missing_strategy="median",
        ...     outlier_action="cap",
        ...     encode=True,
        ...     normalize=True,
        ... )
        >>> cleaned_df = cleaner.fit_transform(df)
        >>> print(cleaner.report())
    """

    def __init__(
        self,
        *,
        missing_strategy: Literal["mean", "median", "mode", "knn"] = "mean",
        missing_columns: Optional[List[str]] = None,
        outlier_method: Literal["iqr", "zscore"] = "iqr",
        outlier_action: Literal["cap", "remove", "flag"] = "cap",
        outlier_columns: Optional[List[str]] = None,
        dedup_threshold: float = 0.9,
        dedup_subset_columns: Optional[List[str]] = None,
        dedup_exact_first: bool = True,
        currency_columns: Optional[List[str]] = None,
        date_columns: Optional[List[str]] = None,
        encode: bool = False,
        cardinality_threshold: int = 10,
        normalize: bool = False,
        skew_threshold: float = 1.0,
        outlier_threshold_norm: float = 0.05,
        default_scaler: str = "standard",
        verbose: bool = False,
    ) -> None:
        if verbose:
            logging.getLogger("dataforge").setLevel(logging.DEBUG)

        self.verbose = verbose
        self.encode = encode
        self.normalize = normalize

        # Instantiate handlers (no cleaning logic here — only delegation)
        self._format_normalizer = FormatNormalizer(
            currency_columns=currency_columns,
            date_columns=date_columns,
        )
        self._missing_handler = MissingValueHandler(
            strategy=missing_strategy,
            columns=missing_columns,
        )
        self._outlier_handler = OutlierHandler(
            method=outlier_method,
            action=outlier_action,
            columns=outlier_columns,
        )
        self._dup_handler = DuplicateHandler(
            threshold=dedup_threshold,
            subset_columns=dedup_subset_columns,
            exact_first=dedup_exact_first,
        )

        # Encoding & normalization — only instantiated when opted-in
        self._encoder: Optional[Encoder] = None
        if self.encode:
            self._encoder = Encoder(
                cardinality_threshold=cardinality_threshold,
                verbose=verbose,
            )

        self._normalizer: Optional[Normalizer] = None
        if self.normalize:
            self._normalizer = Normalizer(
                skew_threshold=skew_threshold,
                outlier_threshold=outlier_threshold_norm,
                default_scaler=default_scaler,
                verbose=verbose,
            )

        # Metrics populated by fit / fit_transform
        self._report: Dict[str, Any] = {}
        self._fitted: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "DataCleaner":
        """Learn cleaning parameters from ``df``.

        Calls :meth:`fit` on each handler in pipeline order. Stores
        baseline shape/missing stats.

        Args:
            df: Input DataFrame to learn from.

        Returns:
            self
        """
        # 1. Normalize formats first so numeric columns are correctly typed
        out = self._format_normalizer.transform(df)

        # 2. Missing value imputation
        self._missing_handler.fit(out)
        out = self._missing_handler.transform(out)

        # 3. Outlier handling
        self._outlier_handler.fit(out)
        out = self._outlier_handler.transform(out)

        # 4. DuplicateHandler is stateless — no fit needed
        out, _ = self._dup_handler.transform(out)

        # 5. Encoding (opt-in)
        if self._encoder is not None:
            # Capture numeric columns *before* encoding for the normalizer.
            # This ensures label-encoded (now integer) columns won't be
            # mistakenly re-scaled by the Normalizer.
            pre_encode_numeric_cols = (
                out.select_dtypes(include=["number"]).columns.tolist()
            )

            self._encoder.fit(out)
            out = self._encoder.transform(out)

            # 6. Normalization (opt-in) — exclude label-encoded columns
            if self._normalizer is not None:
                label_encoded_cols = [
                    col
                    for col, info in self._encoder.get_encoding_plan().items()
                    if info["method"] == "label"
                ]
                # Only scale columns that were numeric before encoding and
                # are NOT label-encoded categorical columns
                norm_columns = [
                    c
                    for c in pre_encode_numeric_cols
                    if c not in label_encoded_cols and c in out.columns
                ]
                self._normalizer.columns = norm_columns
                self._normalizer.fit(out)
        elif self._normalizer is not None:
            # 6. Normalization without encoding — scale all numeric columns
            self._normalizer.fit(out)

        # Capture baseline metrics
        self._report = {
            "rows_before": len(df),
            "missing_before": int(df.isna().sum().sum()),
            # placeholders updated after transform
            "rows_after": None,
            "missing_after": None,
            "duplicates_removed": None,
            "outliers_handled": None,
        }
        self._fitted = True
        logger.info("DataCleaner fitted on DataFrame with shape %s.", df.shape)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply all cleaning steps to ``df`` in the prescribed order.

        Pipeline order:
        FormatNormalizer → MissingValueHandler → OutlierHandler →
        DuplicateHandler → Encoder → Normalizer

        Args:
            df: DataFrame to clean. Not mutated in place.

        Returns:
            Cleaned DataFrame.

        Raises:
            ValueError: If :meth:`fit` has not been called.
        """
        if not self._fitted:
            raise ValueError(
                "DataCleaner has not been fitted yet. "
                "Call .fit() or .fit_transform() before .transform()."
            )

        # 1. Format normalization
        out = self._format_normalizer.transform(df)

        # 2. Missing value imputation
        out = self._missing_handler.transform(out)

        # Count outliers before removal/flagging for the report
        outlier_count = self._count_outliers(out)

        # 3. Outlier handling
        out = self._outlier_handler.transform(out)

        # 4. Duplicate removal
        out, dup_removed = self._dup_handler.transform(out)

        # 5. Encoding (opt-in)
        if self._encoder is not None:
            out = self._encoder.transform(out)

        # 6. Normalization (opt-in)
        if self._normalizer is not None:
            out = self._normalizer.transform(out)

        # Update report metrics
        self._report.update(
            {
                "rows_after": len(out),
                "missing_after": int(out.isna().sum().sum()),
                "duplicates_removed": dup_removed,
                "outliers_handled": outlier_count,
            }
        )
        logger.info(
            "DataCleaner transform complete: %d → %d rows, %d duplicates removed.",
            self._report["rows_before"],
            len(out),
            dup_removed,
        )
        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in a single call.

        Args:
            df: Input DataFrame.

        Returns:
            Cleaned DataFrame.
        """
        return self.fit(df).transform(df)

    def report(self) -> Dict[str, Any]:
        """Return a dict with before/after cleaning metrics.

        Must be called after :meth:`fit_transform` (or after both :meth:`fit`
        and :meth:`transform`).

        Returns:
            Dict with keys: ``missing_before``, ``missing_after``,
            ``rows_before``, ``rows_after``, ``duplicates_removed``,
            ``outliers_handled``, and optionally ``encoding_plan`` and
            ``scaling_plan``.

        Raises:
            ValueError: If the cleaner has not been fitted yet.
        """
        if not self._fitted:
            raise ValueError("Call .fit_transform() before .report().")

        result = dict(self._report)

        # Include encoding/scaling plans when the steps are active
        result["encoding_plan"] = (
            self._encoder.get_encoding_plan()
            if self._encoder is not None
            else None
        )
        result["scaling_plan"] = (
            self._normalizer.get_scaling_plan()
            if self._normalizer is not None
            else None
        )

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _count_outliers(self, df: pd.DataFrame) -> int:
        """Count total outlier values across all tracked columns.

        Args:
            df: DataFrame to inspect.

        Returns:
            Total number of outlier values detected.
        """
        bounds = self._outlier_handler.bounds_ or {}
        total = 0
        for col, (lower, upper) in bounds.items():
            if col in df.columns:
                total += int(((df[col] < lower) | (df[col] > upper)).sum())
        return total
