"""
Unit Tests – Titanic Data Cleaning Pipeline
============================================
Run with:  pytest tests/ -v
"""

import sys
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, "src")

from data_cleaning import (
    handle_missing,
    cap_outliers,
    engineer_features,
    encode_features,
    drop_columns,
)


# ── Fixtures ────────────────────────────────────────────────────────────────────
@pytest.fixture
def raw_sample() -> pd.DataFrame:
    """Minimal Titanic-like dataframe with deliberate issues."""
    return pd.DataFrame(
        {
            "survived": [0, 1, 1, 0, 1],
            "pclass": [3, 1, 2, 3, 1],
            "sex": ["male", "female", "male", "female", "female"],
            "age": [22.0, np.nan, 35.0, np.nan, 58.0],
            "sibsp": [1, 0, 0, 0, 0],
            "parch": [0, 0, 0, 0, 1],
            "fare": [7.25, 71.28, 13.00, 8.05, 512.33],
            "embarked": ["S", "C", np.nan, "S", "C"],
            "deck": ["A", np.nan, "B", np.nan, "C"],
            "embark_town": ["Southampton", "Cherbourg", None, "Southampton", "Cherbourg"],
            "alive": ["no", "yes", "yes", "no", "yes"],
            "who": ["man", "woman", "man", "woman", "woman"],
            "adult_male": [True, False, True, False, False],
            "class": ["Third", "First", "Second", "Third", "First"],
        }
    )


# ── drop_columns ───────────────────────────────────────────────────────────────
class TestDropColumns:
    def test_drops_specified_columns(self, raw_sample):
        result = drop_columns(raw_sample)
        for col in ["deck", "embark_town", "alive", "who", "adult_male", "class"]:
            assert col not in result.columns, f"Column '{col}' should have been dropped"

    def test_keeps_required_columns(self, raw_sample):
        result = drop_columns(raw_sample)
        for col in ["survived", "pclass", "sex", "age", "fare", "embarked"]:
            assert col in result.columns

    def test_handles_missing_drop_cols_gracefully(self, raw_sample):
        raw_sample = raw_sample.drop(columns=["deck"])
        result = drop_columns(raw_sample)  # should not raise
        assert "deck" not in result.columns


# ── handle_missing ─────────────────────────────────────────────────────────────
class TestHandleMissing:
    def test_no_nulls_after_imputation(self, raw_sample):
        df = drop_columns(raw_sample)
        df = handle_missing(df)
        assert df[["age", "embarked", "fare"]].isnull().sum().sum() == 0

    def test_age_imputed_with_group_median(self, raw_sample):
        df = drop_columns(raw_sample)
        df_clean = handle_missing(df)
        assert df_clean["age"].isnull().sum() == 0
        # Imputed age should be reasonable (0–100)
        assert df_clean["age"].between(0, 100).all()

    def test_embarked_imputed_with_mode(self, raw_sample):
        df = drop_columns(raw_sample)
        df_clean = handle_missing(df)
        assert df_clean["embarked"].isnull().sum() == 0
        assert df_clean["embarked"].isin(["S", "C", "Q"]).all()


# ── cap_outliers ───────────────────────────────────────────────────────────────
class TestCapOutliers:
    def test_no_values_above_99th_percentile(self, raw_sample):
        df = drop_columns(raw_sample)
        df = handle_missing(df)
        hi = df["fare"].quantile(0.99)
        df_capped = cap_outliers(df, cols=["fare"])
        assert df_capped["fare"].max() <= hi + 1e-6

    def test_row_count_unchanged(self, raw_sample):
        df = drop_columns(raw_sample)
        df = handle_missing(df)
        n_before = len(df)
        df_capped = cap_outliers(df)
        assert len(df_capped) == n_before


# ── engineer_features ──────────────────────────────────────────────────────────
class TestEngineerFeatures:
    def test_family_size_computed_correctly(self, raw_sample):
        df = drop_columns(raw_sample)
        df = handle_missing(df)
        df = engineer_features(df)
        expected = raw_sample["sibsp"] + raw_sample["parch"] + 1
        pd.testing.assert_series_equal(df["family_size"].reset_index(drop=True),
                                       expected.reset_index(drop=True), check_names=False)

    def test_is_alone_binary(self, raw_sample):
        df = drop_columns(raw_sample)
        df = handle_missing(df)
        df = engineer_features(df)
        assert set(df["is_alone"].unique()).issubset({0, 1})

    def test_age_band_categories(self, raw_sample):
        df = drop_columns(raw_sample)
        df = handle_missing(df)
        df = engineer_features(df)
        valid_bands = {"child", "teen", "young_adult", "adult", "senior"}
        actual = set(df["age_band"].dropna().astype(str).unique())
        assert actual.issubset(valid_bands)

    def test_fare_per_person_positive(self, raw_sample):
        df = drop_columns(raw_sample)
        df = handle_missing(df)
        df = engineer_features(df)
        assert (df["fare_per_person"] > 0).all()


# ── encode_features ────────────────────────────────────────────────────────────
class TestEncodeFeatures:
    def setup_method(self):
        """Prepare a cleaned+engineered dataframe for encoding tests."""
        self.df_raw = pd.DataFrame(
            {
                "survived": [0, 1, 1],
                "pclass": [3, 1, 2],
                "sex": ["male", "female", "male"],
                "age": [22.0, 38.0, 35.0],
                "sibsp": [1, 0, 0],
                "parch": [0, 0, 0],
                "fare": [7.25, 71.28, 13.00],
                "embarked": ["S", "C", "S"],
            }
        )

    def test_sex_encoded_as_binary(self):
        df = engineer_features(self.df_raw.copy())
        df = encode_features(df)
        assert set(df["sex"].unique()).issubset({0, 1})

    def test_no_string_columns_remain_in_ohe_cols(self):
        df = engineer_features(self.df_raw.copy())
        df = encode_features(df)
        # embarked and age_band should have been one-hot encoded (no longer object)
        assert "embarked" not in df.columns
        assert "age_band" not in df.columns

    def test_output_is_dataframe(self):
        df = engineer_features(self.df_raw.copy())
        result = encode_features(df)
        assert isinstance(result, pd.DataFrame)


# ── Integration ────────────────────────────────────────────────────────────────
class TestFullPipeline:
    def test_pipeline_produces_no_nulls_in_key_cols(self, raw_sample):
        df = drop_columns(raw_sample)
        df = handle_missing(df)
        df = cap_outliers(df)
        df = engineer_features(df)
        df = encode_features(df)
        key_cols = ["survived", "sex", "fare", "family_size", "is_alone"]
        existing = [c for c in key_cols if c in df.columns]
        assert df[existing].isnull().sum().sum() == 0

    def test_pipeline_row_count_preserved(self, raw_sample):
        n = len(raw_sample)
        df = drop_columns(raw_sample)
        df = handle_missing(df)
        df = cap_outliers(df)
        df = engineer_features(df)
        df = encode_features(df)
        assert len(df) == n
