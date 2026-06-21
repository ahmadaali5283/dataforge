"""EDA profiling utilities."""

from __future__ import annotations

import logging
from typing import Any, Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DataProfiler:
    """Generates exploratory data analysis (EDA) summaries and HTML reports.

    Example:
        >>> profiler = DataProfiler()
        >>> summary = profiler.summary(df)
        >>> profiler.generate_html_report(df, "reports/profile.html")
    """

    def summary(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a per-column summary DataFrame.

        For each column the summary contains:

        * ``dtype`` — pandas dtype string.
        * ``missing_pct`` — percentage of missing values (0–100).
        * ``unique_count`` — number of distinct non-null values.
        * ``mean`` — mean (numeric columns only, else ``NaN``).
        * ``median`` — median (numeric columns only, else ``NaN``).
        * ``std`` — standard deviation (numeric columns only, else ``NaN``).

        Args:
            df: Input DataFrame to profile.

        Returns:
            DataFrame indexed by column name with the statistics above.
        """
        records = []
        for col in df.columns:
            series = df[col]
            missing_pct = round(series.isna().mean() * 100, 2)
            unique_count = series.nunique(dropna=True)

            if pd.api.types.is_numeric_dtype(series):
                mean = round(float(series.mean()), 4) if not series.dropna().empty else np.nan
                median = round(float(series.median()), 4) if not series.dropna().empty else np.nan
                std = round(float(series.std()), 4) if not series.dropna().empty else np.nan
            else:
                mean = median = std = np.nan

            records.append(
                {
                    "column": col,
                    "dtype": str(series.dtype),
                    "missing_pct": missing_pct,
                    "unique_count": unique_count,
                    "mean": mean,
                    "median": median,
                    "std": std,
                }
            )

        result = pd.DataFrame(records).set_index("column")
        return result

    def generate_html_report(self, df: pd.DataFrame, output_path: str) -> None:
        """Generate a full HTML profile report using ydata-profiling.

        Args:
            df: DataFrame to profile.
            output_path: File path where the HTML report will be saved.

        Raises:
            ImportError: If ``ydata_profiling`` is not installed.
        """
        try:
            from ydata_profiling import ProfileReport
        except ImportError as exc:
            raise ImportError(
                "ydata-profiling is required to generate HTML reports. "
                "Install it with: pip install ydata-profiling"
            ) from exc

        logger.info("Generating HTML profile report → %s", output_path)
        profile = ProfileReport(df, title="DataForge Profile Report", explorative=True)
        profile.to_file(output_path)
        logger.info("HTML report saved to %s", output_path)

    def compare(self, df_before: pd.DataFrame, df_after: pd.DataFrame) -> Dict[str, Any]:
        """Compare before/after DataFrames and return a metrics dict.

        Returns the same structure as :meth:`~dataforge.cleaner.DataCleaner.report`.

        Args:
            df_before: Original DataFrame before cleaning.
            df_after: DataFrame after cleaning.

        Returns:
            Dict with keys: ``missing_before``, ``missing_after``,
            ``rows_before``, ``rows_after``, ``duplicates_removed``,
            ``outliers_handled``.
        """
        rows_before = len(df_before)
        rows_after = len(df_after)
        missing_before = int(df_before.isna().sum().sum())
        missing_after = int(df_after.isna().sum().sum())
        duplicates_removed = rows_before - rows_after  # approximate

        return {
            "rows_before": rows_before,
            "rows_after": rows_after,
            "missing_before": missing_before,
            "missing_after": missing_after,
            "duplicates_removed": duplicates_removed,
            "outliers_handled": None,  # not computable post-hoc without bounds
        }
