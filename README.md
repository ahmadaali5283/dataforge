# DataForge 🔧

> A scikit-learn-style data cleaning and EDA package for messy tabular CSV datasets.

[![Tests](https://github.com/yourusername/dataforge/actions/workflows/tests.yml/badge.svg)](https://github.com/yourusername/dataforge/actions)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 🧩 Problem Statement

Real-world tabular datasets arrive broken: missing values, inconsistent formatting, outliers, near-duplicate rows, mixed currency symbols, and date strings in six different formats. Fixing these issues manually is tedious and error-prone. Existing tools either do too little (pandas) or too much (AutoML black boxes).

**DataForge** fills the gap — a lightweight, composable, scikit-learn-style pipeline that gives you precise control over every cleaning step while staying easy enough to use in a Jupyter notebook or a production script.

---

## ✅ Solution Summary

DataForge exposes a single `DataCleaner` orchestrator backed by six specialized transformers:

| Transformer | What it does |
|---|---|
| `FormatNormalizer` | Strips currency symbols (`$`, `Rs.`, `USD`, `€`…), parses mixed-format dates |
| `MissingValueHandler` | Imputes with mean / median / mode / KNN per column type |
| `OutlierHandler` | Detects via IQR or z-score; caps, removes, or flags outliers |
| `DuplicateHandler` | Removes exact duplicates; fuzzy near-dedup via `rapidfuzz` |
| `Encoder` | Auto-selects one-hot vs label encoding per column based on cardinality |
| `Normalizer` | Auto-selects RobustScaler vs StandardScaler per column based on skew/outliers |

All transformers follow the sklearn `.fit()` / `.transform()` / `.fit_transform()` API. The orchestrator contains **zero cleaning logic** — it only delegates.

---

## 📊 Before / After Metrics (Real Pipeline Run)

Generated from `data/raw/sample_messy.csv` — a 367-row synthetic messy dataset with deliberate imperfections:

| Metric | Before | After |
|---|---|---|
| **Rows** | 367 | 367 |
| **Total missing values** | 91 | 0 |
| **Missing %** | 3.54% | 0.00% |
| **Outliers detected (age)** | 16 | 0 (capped to IQR bounds) |
| **Near-duplicate rows removed** | — | 0 (exact: 0) |
| **Date parse failures** | — | 5 (intentionally malformed → NaT) |
| **Price column** | Mixed strings (`$1,200`, `Rs. 722`, `1500 USD`) | Uniform `float64` |
| **join_date column** | 4 different string formats | `datetime64[us]` |

> **How these numbers were generated**: Run `python generate_sample_data.py` then `python run_pipeline.py` from the project root. The output is printed to stdout and the cleaned CSV is saved to `data/processed/sample_clean.csv`.

---

## 🚀 Quickstart

### Install

```bash
git clone https://github.com/yourusername/dataforge.git
cd dataforge
pip install -e .
```

### Clean a CSV in 5 lines

```python
import pandas as pd
from dataforge import DataCleaner

df = pd.read_csv("data/raw/sample_messy.csv")

cleaner = DataCleaner(
    missing_strategy="median",        # mean | median | mode | knn
    outlier_method="iqr",             # iqr  | zscore
    outlier_action="cap",             # cap  | remove | flag
    dedup_threshold=0.9,
    currency_columns=["price"],
    date_columns=["join_date"],
    encode=True,                      # opt-in: auto-encode categoricals
    normalize=True,                   # opt-in: auto-scale numerics
)

df_clean = cleaner.fit_transform(df)
print(cleaner.report())
```

### Example output of `cleaner.report()`

```python
{
    'rows_before': 367,
    'missing_before': 91,
    'rows_after': 367,
    'missing_after': 0,
    'duplicates_removed': 0,
    'outliers_handled': 16,
    'encoding_plan': {
        'category': {'method': 'onehot', 'n_unique': 4},
        'city': {'method': 'label', 'n_unique': 120},
    },
    'scaling_plan': {
        'price': {'method': 'robust', 'skew': 2.3, 'outlier_pct': 0.08},
        'age': {'method': 'standard', 'skew': 0.2, 'outlier_pct': 0.01},
    },
}
```

### EDA Profile

```python
from dataforge.profiler import DataProfiler

profiler = DataProfiler()
print(profiler.summary(df_clean))

# Generate a full HTML report (requires ydata-profiling)
profiler.generate_html_report(df_clean, "reports/profile.html")
```

---

## 🧠 Rule-Based Encoding & Normalization

DataForge's `Encoder` and `Normalizer` don't use fixed strategies — they **inspect each column** and choose the best method automatically.

### Encoder: one-hot vs label encoding

For each categorical column, the encoder checks the number of unique values:

| Cardinality | Method | Rationale |
|---|---|---|
| `nunique ≤ threshold` (default 10) | **One-hot** | Preserves nominal nature; manageable number of new columns |
| `nunique > threshold` | **Label** | Avoids dimensionality explosion at the cost of implied ordering |

```python
from dataforge.transformers.encoding import Encoder

enc = Encoder(cardinality_threshold=10)
df_encoded = enc.fit_transform(df)

print(enc.get_encoding_plan())
# {'category': {'method': 'onehot', 'n_unique': 4},
#  'city':     {'method': 'label',  'n_unique': 120}}
```

### Normalizer: RobustScaler vs StandardScaler

For each numeric column, the normalizer computes skewness and outlier proportion:

| Condition | Scaler | Rationale |
|---|---|---|
| `abs(skew) > 1.0` **or** `outlier% > 5%` | **RobustScaler** | Uses median/IQR; resistant to outliers |
| Otherwise | **StandardScaler** | Mean=0, std=1; preferred by most ML algorithms |

```python
from dataforge.transformers.normalization import Normalizer

norm = Normalizer(skew_threshold=1.0, outlier_threshold=0.05)
df_scaled = norm.fit_transform(df)

print(norm.get_scaling_plan())
# {'price': {'method': 'robust',   'skew': 2.3, 'outlier_pct': 0.08},
#  'age':   {'method': 'standard', 'skew': 0.2, 'outlier_pct': 0.01}}

# Reverse scaling when needed:
df_original_scale = norm.inverse_transform(df_scaled)
```

> **Design note**: Both steps are **opt-in** (`encode=False`, `normalize=False` by default) in `DataCleaner`. Many users want clean data for BI dashboards, not ML pipelines.

---

## 🏗️ Architecture

```
DataCleaner (orchestrator — zero cleaning logic)
│
├── FormatNormalizer      ← step 1: parse currency & dates first
├── MissingValueHandler   ← step 2: impute NaNs
├── OutlierHandler        ← step 3: detect & handle outliers
├── DuplicateHandler      ← step 4: exact + fuzzy dedup
├── Encoder               ← step 5: auto-encode categoricals (opt-in)
└── Normalizer            ← step 6: auto-scale numerics (opt-in)
```

The fixed pipeline order matters:
- **Format normalization** must run before imputation so numeric type detection works correctly on currency columns.
- **Encoding** must run before normalization because one-hot columns (binary 0/1) should NOT be scaled. Label-encoded columns are explicitly excluded from the `Normalizer`'s target list to prevent re-scaling ordinal integers.

All transformers:
- Accept `pd.DataFrame`, return a **copy** (never mutate input)
- Use sklearn-style trailing-underscore fitted attributes (`fill_values_`, `bounds_`, `encoding_plan_`, `scaling_plan_`)
- Raise `ValueError` if `.transform()` is called before `.fit()`
- Use Python type hints and Google-style docstrings throughout

---

## 🛠️ Tech Stack

| Library | Role |
|---|---|
| `pandas >= 2.0` | Core data structures |
| `numpy >= 1.24` | Numerical operations |
| `scikit-learn >= 1.3` | `KNNImputer`, `LabelEncoder`, `RobustScaler`, `StandardScaler`, `MinMaxScaler` |
| `scipy >= 1.10` | Skewness computation for auto-normalizer |
| `rapidfuzz >= 3.0` | Fast fuzzy string matching for near-dedup |
| `ydata-profiling >= 4.6` | HTML EDA report (optional) |
| `streamlit >= 1.30` | Interactive demo app |
| `pytest >= 7.4` | Test suite |

---

## 🧪 Running Tests

```bash
# Install dev dependencies
pip install -e .
pip install pytest pytest-cov

# Run all tests with verbose output
pytest tests/ -v

# Run with coverage report
pytest tests/ --cov=dataforge --cov-report=term-missing
```

Tests are organized per transformer:

```
tests/
├── test_cleaner.py          # end-to-end pipeline + report() + orchestration checks
├── test_missing_values.py   # MissingValueHandler (all 4 strategies + edge cases)
├── test_outliers.py         # OutlierHandler (IQR/zscore × cap/remove/flag)
├── test_duplicates.py       # DuplicateHandler (exact + fuzzy dedup)
├── test_formatting.py       # FormatNormalizer (currency variants + date coercion)
├── test_encoding.py         # Encoder (auto one-hot/label + edge cases)
└── test_normalization.py    # Normalizer (auto robust/standard + inverse_transform)
```

---

## 🖥️ Streamlit Demo App

```bash
streamlit run app/streamlit_app.py
```

Upload any CSV → configure cleaning options in the sidebar → click **Clean Data** → inspect metrics and download the result.

---

## 📁 Repository Structure

```
dataforge/
├── dataforge/                  # Python package
│   ├── __init__.py             # exposes DataCleaner, DataProfiler
│   ├── cleaner.py              # DataCleaner orchestrator
│   ├── profiler.py             # DataProfiler EDA class
│   ├── utils.py                # shared helpers
│   └── transformers/
│       ├── missing_values.py   # MissingValueHandler
│       ├── outliers.py         # OutlierHandler
│       ├── duplicates.py       # DuplicateHandler
│       ├── formatting.py       # FormatNormalizer
│       ├── encoding.py         # Encoder (auto one-hot / label)
│       └── normalization.py    # Normalizer (auto robust / standard / minmax)
├── tests/                      # pytest suite
├── app/streamlit_app.py        # Streamlit demo
├── data/raw/                   # raw input CSVs (excluded from git if large)
├── data/processed/             # cleaned output CSVs
├── notebooks/demo_walkthrough.ipynb
├── reports/                    # ydata-profiling HTML reports
├── .github/workflows/tests.yml # CI: pytest on every push & PR
├── generate_sample_data.py     # reproducible messy dataset generator
├── run_pipeline.py             # reproduce README metrics
├── requirements.txt
└── setup.py
```

---

## 📄 License

MIT — see [LICENSE](LICENSE).
