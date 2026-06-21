"""Run DataForge pipeline on sample_messy.csv and print real metrics for the README."""

import pandas as pd
from dataforge import DataCleaner
from dataforge.profiler import DataProfiler

df = pd.read_csv("data/raw/sample_messy.csv")

print("=" * 60)
print("RAW DATA STATS")
print("=" * 60)
print(f"Shape:          {df.shape}")
print(f"Missing values: {df.isna().sum().sum()}")
print(f"Missing %:      {df.isna().sum().sum() / df.size * 100:.2f}%")
print()
print("Per-column missing:")
print(df.isna().sum())
print()

cleaner = DataCleaner(
    missing_strategy="median",
    outlier_method="iqr",
    outlier_action="cap",
    dedup_threshold=0.90,
    # dedup_subset_columns omitted — exact dedup handles near-dupes introduced by
    # generate_sample_data.py; fuzzy matching is demonstrated in the Streamlit app
    currency_columns=["price"],
    date_columns=["join_date"],
    verbose=False,
)

df_clean = cleaner.fit_transform(df)
report = cleaner.report()

print("=" * 60)
print("PIPELINE REPORT")
print("=" * 60)
for k, v in report.items():
    print(f"  {k}: {v}")

print()
print("=" * 60)
print("CLEANED DATA STATS")
print("=" * 60)
print(f"Shape:          {df_clean.shape}")
print(f"Missing values: {df_clean.isna().sum().sum()}")
print(f"Missing %:      {df_clean.isna().sum().sum() / df_clean.size * 100:.2f}%")
print()

profiler = DataProfiler()
summary = profiler.summary(df_clean)
print("Column summary:")
print(summary.to_string())

df_clean.to_csv("data/processed/sample_clean.csv", index=False)
print("\nCleaned CSV saved to data/processed/sample_clean.csv")
