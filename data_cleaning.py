"""
Titanic Dataset - Data Cleaning Module
=======================================
Handles all cleaning steps: missing values, outliers, encoding, and feature engineering.
"""

import pandas as pd
import numpy as np
from pathlib import Path


# ── Paths ──────────────────────────────────────────────────────────────────────
RAW_DATA_PATH = Path("data/raw/titanic.csv")
PROCESSED_DATA_PATH = Path("data/processed/titanic_clean.csv")


# ── 1. Load ────────────────────────────────────────────────────────────────────
def load_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load raw Titanic CSV from disk (or download via seaborn if missing)."""
    if path.exists():
        df = pd.read_csv(path)
        print(f"[✓] Loaded data from {path}  →  {df.shape[0]:,} rows × {df.shape[1]} cols")
    else:
        print("[!] Raw file not found – downloading from seaborn datasets …")
        import seaborn as sns
        df = sns.load_dataset("titanic")
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        print(f"[✓] Saved to {path}")
    return df


# ── 2. Inspect ─────────────────────────────────────────────────────────────────
def inspect_data(df: pd.DataFrame) -> None:
    """Print a structured summary of the dataframe."""
    print("\n" + "=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"  Shape        : {df.shape}")
    print(f"  Duplicates   : {df.duplicated().sum()}")
    print(f"\n  Dtypes:\n{df.dtypes.to_string()}")
    print(f"\n  Missing Values (count | %):")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    summary = pd.DataFrame({"count": missing, "%": missing_pct})
    print(summary[summary["count"] > 0].to_string())
    print("=" * 60 + "\n")


# ── 3. Drop irrelevant / leaky columns ────────────────────────────────────────
COLS_TO_DROP = ["deck", "embark_town", "alive", "who", "adult_male", "class"]


def drop_columns(df: pd.DataFrame, cols: list = COLS_TO_DROP) -> pd.DataFrame:
    """Remove columns that are redundant, leaky, or too sparse."""
    existing = [c for c in cols if c in df.columns]
    df = df.drop(columns=existing)
    print(f"[✓] Dropped columns: {existing}")
    return df


# ── 4. Handle missing values ───────────────────────────────────────────────────
def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strategy per column:
      - age       → median imputation (grouped by pclass + sex)
      - embarked  → mode imputation
      - fare      → median imputation
    """
    # Age: group-wise median
    df["age"] = df.groupby(["pclass", "sex"])["age"].transform(
        lambda x: x.fillna(x.median())
    )
    # Fallback for any remaining NaN
    df["age"].fillna(df["age"].median(), inplace=True)

    # Embarked: mode
    df["embarked"].fillna(df["embarked"].mode()[0], inplace=True)

    # Fare: median
    df["fare"].fillna(df["fare"].median(), inplace=True)

    print(f"[✓] Missing values handled  →  remaining NaN: {df.isnull().sum().sum()}")
    return df


# ── 5. Outlier treatment ───────────────────────────────────────────────────────
def cap_outliers(df: pd.DataFrame, cols: list = ["age", "fare"]) -> pd.DataFrame:
    """
    Winsorise numeric columns at 1st / 99th percentile to reduce outlier impact
    while preserving row count.
    """
    for col in cols:
        if col not in df.columns:
            continue
        lo, hi = df[col].quantile([0.01, 0.99])
        before = df[col].copy()
        df[col] = df[col].clip(lower=lo, upper=hi)
        changed = (before != df[col]).sum()
        print(f"[✓] Capped '{col}'  [{lo:.2f}, {hi:.2f}]  →  {changed} values clipped")
    return df


# ── 6. Feature engineering ─────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create useful derived features from raw columns."""
    # Family size & lone traveller flag
    df["family_size"] = df["sibsp"] + df["parch"] + 1
    df["is_alone"] = (df["family_size"] == 1).astype(int)

    # Age buckets
    df["age_band"] = pd.cut(
        df["age"],
        bins=[0, 12, 18, 35, 60, 100],
        labels=["child", "teen", "young_adult", "adult", "senior"],
    )

    # Fare per person (proxy for cabin class upgrade)
    df["fare_per_person"] = (df["fare"] / df["family_size"]).round(4)

    print("[✓] Engineered: family_size, is_alone, age_band, fare_per_person")
    return df


# ── 7. Encode categoricals ─────────────────────────────────────────────────────
ORDINAL_MAP = {"pclass": {1: "first", 2: "second", 3: "third"}}
BINARY_MAP = {"sex": {"male": 1, "female": 0}}
ONEHOT_COLS = ["embarked", "age_band"]


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply binary encoding, ordinal labels, and one-hot encoding."""
    # Binary
    for col, mapping in BINARY_MAP.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)

    # Readable ordinal labels
    for col, mapping in ORDINAL_MAP.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)

    # One-hot
    existing_ohe = [c for c in ONEHOT_COLS if c in df.columns]
    df = pd.get_dummies(df, columns=existing_ohe, drop_first=False)

    print(f"[✓] Encoded features  →  final shape: {df.shape}")
    return df


# ── 8. Save ────────────────────────────────────────────────────────────────────
def save_clean_data(df: pd.DataFrame, path: Path = PROCESSED_DATA_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[✓] Clean dataset saved → {path}")


# ── Pipeline orchestrator ──────────────────────────────────────────────────────
def run_pipeline() -> pd.DataFrame:
    print("\n🚢  TITANIC DATA CLEANING PIPELINE\n")
    df = load_data()
    inspect_data(df)
    df = drop_columns(df)
    df = handle_missing(df)
    df = cap_outliers(df)
    df = engineer_features(df)
    df = encode_features(df)
    save_clean_data(df)
    print("\n✅  Pipeline complete!\n")
    return df


if __name__ == "__main__":
    run_pipeline()
