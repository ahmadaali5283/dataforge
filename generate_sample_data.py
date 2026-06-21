"""Generate a synthetic messy dataset for DataForge demo and README metrics."""

import random
import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

N = 350  # total rows

# ── Base clean data ────────────────────────────────────────────────────────────
names_pool = [
    "Alice Johnson", "Bob Smith", "Carol White", "David Brown", "Eva Martinez",
    "Frank Lee", "Grace Kim", "Henry Davis", "Iris Wilson", "Jack Taylor",
    "Karen Anderson", "Liam Thomas", "Mia Jackson", "Noah Harris", "Olivia Martin",
    "Paul Thompson", "Quinn Garcia", "Rachel Lewis", "Sam Walker", "Tina Hall",
]

categories_clean = ["Engineering", "Marketing", "Sales", "HR", "Finance", "Operations"]

ages = np.random.normal(35, 10, N).clip(18, 65).round(1)
salaries = np.random.normal(70000, 20000, N).clip(30000, 150000).round(2)
prices_clean = np.random.normal(1500, 500, N).clip(200, 5000).round(2)

df = pd.DataFrame({
    "id": range(1, N + 1),
    "name": [random.choice(names_pool) for _ in range(N)],
    "age": ages,
    "salary": salaries,
    "price": prices_clean,
    "category": [random.choice(categories_clean) for _ in range(N)],
    "join_date": pd.date_range("2018-01-01", periods=N, freq="3D").strftime("%Y-%m-%d"),
})

# ── Introduce ~15% missing values in age and salary ───────────────────────────
missing_age_idx = np.random.choice(N, size=int(N * 0.15), replace=False)
missing_sal_idx = np.random.choice(N, size=int(N * 0.10), replace=False)
df.loc[missing_age_idx, "age"] = np.nan
df.loc[missing_sal_idx, "salary"] = np.nan

# ── Introduce outliers (~3%) ───────────────────────────────────────────────────
outlier_idx = np.random.choice(N, size=int(N * 0.03), replace=False)
df.loc[outlier_idx, "age"] = np.random.choice([120, 150, 200, -5], size=len(outlier_idx))

# ── Inconsistent casing/spacing in category ───────────────────────────────────
noise_idx = np.random.choice(N, size=int(N * 0.3), replace=False)
def mangle_category(val):
    r = random.random()
    if r < 0.33:
        return val.upper()
    elif r < 0.66:
        return val.lower()
    else:
        return f"  {val}  "
df.loc[noise_idx, "category"] = df.loc[noise_idx, "category"].apply(mangle_category)

# ── Mixed currency formats in price ───────────────────────────────────────────
def format_price(val):
    r = random.random()
    if r < 0.33:
        return f"${val:,.2f}"
    elif r < 0.55:
        return f"{val:.2f} USD"
    elif r < 0.70:
        return f"Rs. {val:.0f}"
    elif r < 0.80:
        return f"€{val:.2f}"
    else:
        return str(round(val, 2))
df["price"] = df["price"].apply(format_price)

# ── Mixed date formats ─────────────────────────────────────────────────────────
date_formats = ["%Y-%m-%d", "%d/%m/%Y", "%B %d, %Y", "%m-%d-%Y"]
def mangle_date(val):
    try:
        dt = pd.to_datetime(val)
        fmt = random.choice(date_formats)
        return dt.strftime(fmt)
    except Exception:
        return val
date_noise_idx = np.random.choice(N, size=int(N * 0.5), replace=False)
df.loc[date_noise_idx, "join_date"] = df.loc[date_noise_idx, "join_date"].apply(mangle_date)

# Add a few truly malformed dates
bad_date_idx = np.random.choice(N, size=5, replace=False)
df.loc[bad_date_idx, "join_date"] = ["not-a-date", "32/13/2020", "abcdef", "99-99-99", "????"]

# ── Near-duplicate rows (~5%) ─────────────────────────────────────────────────
def mangle_name(name):
    parts = name.split()
    if len(parts) >= 2 and random.random() < 0.5:
        # Slightly misspell last name
        last = list(parts[-1])
        if len(last) > 2:
            idx = random.randint(1, len(last) - 1)
            last[idx] = random.choice("abcdefghijklmnopqrstuvwxyz")
        parts[-1] = "".join(last)
    return " ".join(parts)

near_dup_count = int(N * 0.05)
near_dup_rows = df.sample(near_dup_count, random_state=99).copy()
near_dup_rows["name"] = near_dup_rows["name"].apply(mangle_name)
near_dup_rows["id"] = range(N + 1, N + near_dup_count + 1)
df = pd.concat([df, near_dup_rows], ignore_index=True)

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = "data/raw/sample_messy.csv"
df.to_csv(out_path, index=False)
print(f"Saved {len(df)} rows × {len(df.columns)} columns to {out_path}")
print(f"Missing values: {df.isna().sum().sum()} ({df.isna().sum().sum() / df.size * 100:.1f}%)")
print(df.head(5).to_string())
