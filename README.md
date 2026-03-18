# 🚢 Titanic – Data Cleaning & Processing Project

A production-style Python project that takes the raw Titanic dataset through a
full data-quality pipeline: inspection → imputation → outlier treatment →
feature engineering → encoding → verified clean output.

---

## 📁 Project Structure

```
titanic-data-cleaning/
├── data/
│   ├── raw/               # Original CSV (auto-downloaded if absent)
│   └── processed/         # titanic_clean.csv – pipeline output
├── notebooks/
│   └── 01_cleaning_eda.py # Jupytext percent-format notebook
├── src/
│   ├── data_cleaning.py   # Full cleaning pipeline (importable + runnable)
│   └── eda.py             # EDA plots saved to reports/figures/
├── tests/
│   └── test_cleaning.py   # Pytest unit + integration tests
├── reports/
│   └── figures/           # Auto-generated PNG plots
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

```bash
# 1 – Clone
git clone https://github.com/<your-username>/titanic-data-cleaning.git
cd titanic-data-cleaning

# 2 – Create virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3 – Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

### Run the full cleaning pipeline
```bash
python src/data_cleaning.py
```
Output → `data/processed/titanic_clean.csv`

### Generate all EDA plots
```bash
python src/eda.py
```
Output → `reports/figures/*.png`

### Open the interactive notebook
```bash
# Convert .py → .ipynb with jupytext, then launch
jupytext --to notebook notebooks/01_cleaning_eda.py
jupyter notebook notebooks/01_cleaning_eda.ipynb
```

### Run tests
```bash
pytest tests/ -v
```

---

## 🔄 Pipeline Steps

| # | Step | Technique |
|---|------|-----------|
| 1 | **Load** | `pd.read_csv` / seaborn auto-download |
| 2 | **Inspect** | Shape, dtypes, missing %, duplicates |
| 3 | **Drop** | Remove leaky/sparse columns (`deck`, `alive`, …) |
| 4 | **Impute** | Age → group median (pclass × sex); embarked → mode; fare → median |
| 5 | **Outliers** | Winsorise `age` & `fare` at 1st–99th percentile |
| 6 | **Engineer** | `family_size`, `is_alone`, `age_band`, `fare_per_person` |
| 7 | **Encode** | Binary (sex), readable ordinal (pclass), one-hot (embarked, age_band) |
| 8 | **Save** | `data/processed/titanic_clean.csv` |

---

## 📊 EDA Figures

| File | Description |
|------|-------------|
| `01_missing_values.png` | Bar chart of % missing per raw column |
| `02_survival_by_demographics.png` | Survival rate by class, sex, port |
| `03_age_distribution.png` | Overlaid histograms (survived vs not) |
| `04_fare_distribution.png` | Raw vs log-transformed fare |
| `05_correlation_heatmap.png` | Feature correlation on cleaned data |
| `06_family_size_survival.png` | Family size vs survival rate (dual-axis) |

---

## 🧪 Tests

Tests cover every pipeline function in isolation **and** as an integration chain:

- `TestDropColumns` – correct columns removed, graceful on missing keys
- `TestHandleMissing` – zero nulls after imputation, sensible age range
- `TestCapOutliers` – values clipped, no rows lost
- `TestEngineerFeatures` – correct arithmetic, binary flags, valid categories
- `TestEncodeFeatures` – sex binary, one-hot cols created, no object remnants
- `TestFullPipeline` – end-to-end: no nulls, row count preserved

---

## 📦 Key Libraries

| Library | Purpose |
|---------|---------|
| `pandas` | Dataframe manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Base plotting |
| `seaborn` | Statistical visualisations |
| `scikit-learn` | (ready for modelling next steps) |
| `pytest` | Unit & integration testing |
| `jupytext` | Version-control-friendly notebooks |

---

## 📈 Next Steps

- [ ] Baseline ML model (Logistic Regression / Random Forest)
- [ ] Hyperparameter tuning with `GridSearchCV`
- [ ] Model evaluation report (confusion matrix, ROC-AUC)
- [ ] MLflow experiment tracking

---

## 📄 License

MIT © 2024
