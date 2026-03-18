"""
Titanic Dataset - Exploratory Data Analysis (EDA)
==================================================
Generates descriptive statistics and saves all plots to reports/figures/.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from pathlib import Path

from data_cleaning import load_data, run_pipeline

FIGURES_DIR = Path("reports/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
PALETTE = {"survived": "#2ecc71", "not survived": "#e74c3c"}


# ── Helper ─────────────────────────────────────────────────────────────────────
def save(fig: plt.Figure, name: str) -> None:
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {path}")


# ── 1. Missing value heatmap ───────────────────────────────────────────────────
def plot_missing(df_raw: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    missing_pct = (df_raw.isnull().mean() * 100).sort_values(ascending=False)
    missing_pct = missing_pct[missing_pct > 0]
    bars = ax.bar(missing_pct.index, missing_pct.values, color="#e67e22", edgecolor="white")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_title("Missing Values by Column (Raw Data)", fontweight="bold", pad=12)
    ax.set_ylabel("% Missing")
    for bar, val in zip(bars, missing_pct.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=9)
    save(fig, "01_missing_values")


# ── 2. Survival rate overview ──────────────────────────────────────────────────
def plot_survival_overview(df_raw: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Survival Rate by Key Demographics", fontweight="bold", fontsize=14)

    groups = [("pclass", "Passenger Class"), ("sex", "Sex"), ("embarked", "Port of Embarkation")]
    for ax, (col, title) in zip(axes, groups):
        if col not in df_raw.columns:
            continue
        survival = df_raw.groupby(col)["survived"].mean() * 100
        survival.plot(kind="bar", ax=ax, color=["#3498db", "#e74c3c", "#2ecc71"][:len(survival)],
                      edgecolor="white", rot=0)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Survival Rate (%)")
        ax.yaxis.set_major_formatter(mtick.PercentFormatter())
        ax.set_ylim(0, 100)
        for bar in ax.patches:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    save(fig, "02_survival_by_demographics")


# ── 3. Age distribution ────────────────────────────────────────────────────────
def plot_age_distribution(df_raw: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    survived = df_raw[df_raw["survived"] == 1]["age"].dropna()
    not_survived = df_raw[df_raw["survived"] == 0]["age"].dropna()

    ax.hist(not_survived, bins=30, alpha=0.6, color="#e74c3c", label="Not Survived", edgecolor="white")
    ax.hist(survived, bins=30, alpha=0.6, color="#2ecc71", label="Survived", edgecolor="white")
    ax.axvline(df_raw["age"].median(), color="#2c3e50", linestyle="--", linewidth=1.5,
               label=f"Median Age ({df_raw['age'].median():.0f})")
    ax.set_title("Age Distribution by Survival Outcome", fontweight="bold", pad=12)
    ax.set_xlabel("Age")
    ax.set_ylabel("Count")
    ax.legend()
    save(fig, "03_age_distribution")


# ── 4. Fare distribution (log scale) ──────────────────────────────────────────
def plot_fare_distribution(df_raw: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Fare Distribution", fontweight="bold")

    axes[0].hist(df_raw["fare"].dropna(), bins=50, color="#9b59b6", edgecolor="white")
    axes[0].set_title("Raw Fare")
    axes[0].set_xlabel("Fare (£)")

    log_fare = np.log1p(df_raw["fare"].dropna())
    axes[1].hist(log_fare, bins=50, color="#1abc9c", edgecolor="white")
    axes[1].set_title("Log-transformed Fare")
    axes[1].set_xlabel("log(1 + Fare)")

    for ax in axes:
        ax.set_ylabel("Count")

    plt.tight_layout()
    save(fig, "04_fare_distribution")


# ── 5. Correlation heatmap (cleaned data) ─────────────────────────────────────
def plot_correlation(df_clean: pd.DataFrame) -> None:
    numeric = df_clean.select_dtypes(include="number")
    corr = numeric.corr()

    fig, ax = plt.subplots(figsize=(14, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.5, ax=ax, annot_kws={"size": 8})
    ax.set_title("Feature Correlation Matrix (Cleaned Data)", fontweight="bold", pad=12)
    plt.tight_layout()
    save(fig, "05_correlation_heatmap")


# ── 6. Family size vs survival ─────────────────────────────────────────────────
def plot_family_size(df_raw: pd.DataFrame) -> None:
    df_raw["family_size"] = df_raw["sibsp"] + df_raw["parch"] + 1
    fam_survival = df_raw.groupby("family_size")["survived"].mean() * 100
    counts = df_raw["family_size"].value_counts().sort_index()

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()

    ax1.bar(counts.index, counts.values, color="#bdc3c7", edgecolor="white", label="Passenger Count")
    ax2.plot(fam_survival.index, fam_survival.values, "o-", color="#e74c3c",
             linewidth=2.5, markersize=8, label="Survival Rate")

    ax1.set_xlabel("Family Size (self + relatives)")
    ax1.set_ylabel("Number of Passengers", color="#7f8c8d")
    ax2.set_ylabel("Survival Rate (%)", color="#e74c3c")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.set_ylim(0, 100)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    ax1.set_title("Family Size vs Survival Rate", fontweight="bold", pad=12)
    save(fig, "06_family_size_survival")


# ── Main ───────────────────────────────────────────────────────────────────────
def run_eda() -> None:
    print("\n📊  TITANIC EDA\n")
    df_raw = load_data()
    df_clean = run_pipeline()

    print("\nGenerating plots …")
    plot_missing(df_raw)
    plot_survival_overview(df_raw)
    plot_age_distribution(df_raw)
    plot_fare_distribution(df_raw)
    plot_correlation(df_clean)
    plot_family_size(df_raw)

    print(f"\n✅  All figures saved to {FIGURES_DIR}\n")


if __name__ == "__main__":
    run_eda()
