"""Duplicate row detection and removal transformer."""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

try:
    from rapidfuzz import fuzz
    _RAPIDFUZZ_AVAILABLE = True
except ImportError:
    _RAPIDFUZZ_AVAILABLE = False
    logger.warning(
        "rapidfuzz is not installed. Near-duplicate detection will be skipped. "
        "Install it with: pip install rapidfuzz"
    )


class DuplicateHandler:
    """Removes exact and near-duplicate rows from a DataFrame.

    Deduplication runs in two steps:

    1. **Exact deduplication** — uses :meth:`pd.DataFrame.duplicated` to drop
       byte-identical rows.
    2. **Fuzzy deduplication** — for the specified ``subset_columns``, computes
       a similarity score between concatenated column values using
       :func:`rapidfuzz.fuzz.ratio`. Rows whose similarity to an earlier row
       exceeds ``threshold × 100`` are considered near-duplicates and removed.

    .. note::
        Fuzzy matching is O(n²) in the worst case. For DataFrames with > 5,000
        rows this may be slow. A future version will add blocking on a key
        column prefix to reduce comparisons.

    Args:
        threshold: Fuzzy similarity threshold in the range [0, 1]. Pairs with
            similarity ≥ ``threshold × 100`` are considered near-duplicates.
            Defaults to ``0.9``.
        subset_columns: List of text columns to concatenate for fuzzy matching.
            If ``None`` and no text columns are detected, fuzzy matching is
            skipped entirely.
        exact_first: If ``True`` (default), perform exact deduplication before
            fuzzy matching. Set to ``False`` to skip exact dedup.

    Example:
        >>> handler = DuplicateHandler(threshold=0.85, subset_columns=["name", "address"])
        >>> deduped_df, removed_count = handler.transform(df)
    """

    def __init__(
        self,
        threshold: float = 0.9,
        subset_columns: Optional[List[str]] = None,
        exact_first: bool = True,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {threshold}.")
        self.threshold = threshold
        self.subset_columns = subset_columns
        self.exact_first = exact_first

    def transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
        """Remove duplicate rows from ``df``.

        Args:
            df: Input DataFrame. Not mutated in place.

        Returns:
            A tuple ``(deduplicated_df, removed_count)`` where
            ``removed_count`` is the total number of rows removed.
        """
        out = df.copy()
        initial_len = len(out)

        # Step 1: Exact duplicates
        if self.exact_first:
            out = out[~out.duplicated()].reset_index(drop=True)
            logger.debug(
                "DuplicateHandler: exact dedup removed %d rows.", initial_len - len(out)
            )

        after_exact = len(out)

        # Step 2: Fuzzy near-duplicates
        fuzzy_removed = 0
        if _RAPIDFUZZ_AVAILABLE and self.subset_columns:
            valid_cols = [c for c in self.subset_columns if c in out.columns]
            if valid_cols:
                fuzzy_removed = self._fuzzy_dedup_inplace(out, valid_cols)
                out = out.reset_index(drop=True)
        elif self.subset_columns and not _RAPIDFUZZ_AVAILABLE:
            logger.warning(
                "subset_columns provided but rapidfuzz is not installed; "
                "skipping near-duplicate detection."
            )

        total_removed = initial_len - len(out)
        logger.info(
            "DuplicateHandler: total removed=%d (exact=%d, fuzzy=%d)",
            total_removed,
            initial_len - after_exact,
            fuzzy_removed,
        )
        return out, total_removed

    def _fuzzy_dedup_inplace(self, df: pd.DataFrame, cols: List[str]) -> int:
        """Perform fuzzy deduplication, modifying ``df`` in place via drop.

        .. warning::
            O(n²) implementation. Acceptable for v1 with small datasets.
            Use blocking for large datasets in a future release.

        Args:
            df: DataFrame to deduplicate (modified in place).
            cols: Columns whose concatenated values are compared.

        Returns:
            Number of rows removed.
        """
        threshold_pct = self.threshold * 100

        # Build string key per row
        keys = df[cols].fillna("").astype(str).agg(" ".join, axis=1).tolist()
        n = len(keys)
        to_drop: set[int] = set()

        # O(n²) pairwise comparison with early exits
        for i in range(n):
            if i in to_drop:
                continue
            for j in range(i + 1, n):
                if j in to_drop:
                    continue
                score = fuzz.ratio(keys[i], keys[j])
                if score >= threshold_pct:
                    to_drop.add(j)

        if to_drop:
            idx_to_drop = df.index[list(to_drop)]
            df.drop(index=idx_to_drop, inplace=True)

        return len(to_drop)
