# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # 🚢 Titanic – End-to-End Data Cleaning & EDA Notebook
#
# **Goal:** Walk through every step of the cleaning pipeline interactively,
# explore the raw data visually, and verify the cleaned output is model-ready.
#
# | Step | Description |
# |------|-------------|
# | 1    | Load & inspect raw data |
# | 2    | Visualise missing values |
# | 3    | Imputation strategies |
# | 4    | Outlier detection & treatment |
# | 5    | Feature engineering |
# | 6    | Encoding & final schema |
# | 7    | Sanity checks |

# %%
import sys
sys.path.insert(0, "../src")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from data_cleaning import (
    load_data, inspect_data, drop_columns,
    handle_missing, cap_outliers, engineer_features,
    encode_features, save_clean_data
)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)

# %% [markdown]
# ## 1. Load & Inspect

# %%
df = load_data()
inspect_data(df)
df.head()

# %% [markdown]
# ## 2. Visualise Missing Values

# %%
fig, ax = plt.subplots(figsize=(10, 4))
missing_pct = (df.isnull().mean() * 100).sort_values(ascending=False)
missing_pct[missing_pct > 0].plot(kind="bar", ax=ax, color="#e67e22")
ax.set_title("% Missing Values per Column")
ax.set_ylabel("% Missing")
plt.tight_layout()
plt.show()

# %% [markdown]
# **Observations:**
# - `deck` has ~77 % missing → drop it.
# - `age` has ~20 % missing → impute with group median.
# - `embarked` has 2 missing → impute with mode.

# %% [markdown]
# ## 3. Drop Redundant Columns & Impute

# %%
df = drop_columns(df)
df = handle_missing(df)
print("Remaining NaN:", df.isnull().sum().sum())

# %% [markdown]
# ## 4. Outlier Detection

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, col in zip(axes, ["age", "fare"]):
    ax.boxplot(df[col].dropna(), vert=False, patch_artist=True,
               boxprops=dict(facecolor="#3498db", alpha=0.6))
    ax.set_title(f"{col.title()} – Before Capping")
    ax.set_xlabel(col)
plt.tight_layout()
plt.show()

# %%
df = cap_outliers(df)

# %% [markdown]
# ## 5. Feature Engineering

# %%
df = engineer_features(df)
print(df[["family_size", "is_alone", "age_band", "fare_per_person"]].head(10))

# Survival rate by age band
age_band_survival = df.groupby("age_band", observed=True)["survived"].mean() * 100
print("\nSurvival rate by age band:\n", age_band_survival.round(1))

# %% [markdown]
# ## 6. Encoding

# %%
df = encode_features(df)
df.info()

# %% [markdown]
# ## 7. Final Sanity Checks

# %%
assert df.isnull().sum().sum() == 0, "❌ Nulls still present!"
assert df.duplicated().sum() == 0,   "❌ Duplicates found!"
assert "survived" in df.columns,     "❌ Target column missing!"

print("✅ All checks passed!")
print(f"   Shape         : {df.shape}")
print(f"   Numeric cols  : {df.select_dtypes('number').shape[1]}")
print(f"   Object cols   : {df.select_dtypes('object').shape[1]}")

# %%
save_clean_data(df)
df.describe().T

# %% [markdown]
# ## Next Steps
# - Feed `data/processed/titanic_clean.csv` into a classifier (e.g. Random Forest, XGBoost).
# - Use `reports/figures/` plots in your project README or report.
# - Run `pytest tests/ -v` to validate the pipeline end-to-end.
