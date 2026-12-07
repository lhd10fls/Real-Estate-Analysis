# Vietnamese Real Estate Analysis & Price Prediction
**Course:** IT4142E – Introduction to Data Science | **School:** SoICT, HUST

An end-to-end, auditable Data Science pipeline to crawl, standardize, analyze, model, and predict residential real estate asking prices across Vietnam with strict chronological + group-isolated evaluation and zero data leakage.

---

## 1. Project Overview & Pipeline Highlights

- **Multi-Source Crawling:** Collects residential real estate listings across 50+ Vietnamese provinces from `batdongsan.com.vn` (Selenium) and `muaban.net` (13,828 raw records $\rightarrow$ 10,173 deduplicated canonical records spanning August–November 2026).
- **Auditable Preprocessing & Label Review:** Deterministically rebuilds canonical datasets from raw CSVs with SHA-256 fingerprints (`quality_report.json`), exact duplicate logs, URL conflict quarantine, HCMC district alignment (`Thủ Đức - Quận 2/9/Thủ Đức` $\rightarrow$ `2`, `9`, `Thủ Đức`), Vietnam coordinate validation, and title-corroborated unit-mismatch price audits (`price_label_review.csv`).
- **Strict Zero-Leakage Feature Engineering (`ml_pipeline.py`):**
  - Models multiplicative pricing directly in **log unit-price space** `log(price / area)` and recovers asking price via `exp(y_hat) * area`.
  - Computes **Hierarchical Coordinate Centroids** (`Ward >= 3 -> District -> City -> Global`), **Spatial KNN `price/m²` surfaces** (global & same-property-type), **m-estimate Target Encodings**, and **OOF ensemble weights** strictly inside **disjoint `GroupKFold(groups=candidate_group_id)`** folds — verified by unit tests to have **`0.000000` self-leakage and `0.000000` group-leakage** (even on tied centroid coordinates).
  - Extracts domain signals from `address` (`ward`, `street`), `front_road_width`, `source`, non-price physical title keywords, geometric ratios (`total_floor_area`, `est_depth`, `aspect_ratio`), rotated coordinates, and Haversine distance to city CBDs.
- **Chronological + Group-Isolated Expanding-Window Evaluation:**
  - Development folds: `Fold 1 (T8 -> T9)` and `Fold 2 (T8–T9 -> T10)`.
  - Independent holdout test: `Fold 3 (Train T8–T10 [N = 7,306] -> Test T11 unseen groups [N = 2,220])`.
  - Strictly enforces `train_groups ∩ val_groups = ∅` and `max(train_date) < min(val_date)` on every fold.
  - Reports **three transparent scopes**: (1) Full Unfiltered Market (`100%` coverage, no target filtering), (2) Deployable Residential Scope (`area <= 225 m²`, `89.1%` coverage), and (3) Post-Hoc IQR Reference Scope (`price <= 39B & area <= 225 m²`, `82.8%` coverage).
- **Single Unified Production Artifact & Streamlit App:** One compressed `modelling/model.joblib` (**19.27 MB**, exact Fold-3 evaluated `SmartRealEstateEnsemble`, verified bit-for-bit against all 2,220 Month 11 test predictions) serves the 4-tab Streamlit application.

---

## 2. Directory Structure

```text
Real-Estate-Analysis/
├── data/
│   ├── raw/                                  # Raw scraped listings (batdongsan, muaban)
│   └── processed/                            # Auditable canonical datasets, manifests & monthly folds
│       ├── canonical_all.csv                 # Canonical dataset (10,173 listings)
│       ├── quality_report.json               # Audit summary, SHA-256 hashes & temporal counts
│       └── monthly_fold/                     # Reviewed snapshot & strictly group-isolated folds
│           ├── canonical_all_cleaned.csv     # Reviewed canonical snapshot (used by EDA, Train & App)
│           ├── price_label_review.csv        # Audit log of title-corroborated unit fixes
│           ├── fold_summary.csv              # Exact fold counts, group-isolation & IQR coverage
│           └── fold_1..fold_3/               # train_full.csv, validation_full.csv, train.csv, validation.csv
├── data_preprocessed/
│   ├── rebuild_dataset.py                    # Deterministic ETL from raw CSVs
│   ├── rebuild_monthly_fold.py               # Label review, coordinate cleanup & group-isolated folds
│   ├── monthly_fold_utils.py                 # Group isolation & filtering utilities
│   ├── test_rebuild.py & test_monthly_fold.py# 14 automated preprocessing & isolation unit tests
│   └── README.md                             # Preprocessing rules & schema documentation
├── data_scraping/
│   ├── scraper.py & utils.py                 # Selenium crawler for batdongsan.com.vn
├── EDA_and_Data_Visualization/
│   └── eda_data_visualize.ipynb              # Audited EDA notebook (built via build_audited_eda.py)
├── modelling/
│   ├── model.joblib                          # Single unified production model (19.27 MB, compressed)
│   ├── metadata.json & selection.json        # Model specs, package versions, dataset hashes & OOF weights
│   ├── advanced_ensemble_pipeline.ipynb      # Official zero-leakage modeling & evaluation notebook
│   ├── ridge_regression.ipynb                # [Historical baseline experiment]
│   ├── random_forest.ipynb                   # [Historical baseline experiment]
│   └── random_forest_xgboost_ensemble.ipynb  # [Historical baseline experiment]
├── reports/
│   ├── metrics.csv                           # Official Month 11 holdout comparison (all 3 scopes)
│   ├── monthly_fold_scope_summary.csv        # Fold 1–3 metrics across all models & scopes
│   ├── segment_errors.csv                    # Error breakdown by source, type, city & price band
│   ├── largest_errors.csv                    # Top 30 largest holdout residuals for diagnostics
│   ├── test_diagnostics.png                  # Full log-log & area-scoped diagnostic scatter plots
│   ├── monthly_fold_diagnostics.png          # Cross-fold comparison vs baselines
│   ├── KET_QUA_THUC_NGHIEM.md                # Detailed Vietnamese experimental report
│   └── eda_review/                           # 13 audited EDA figures & 20 summary CSV tables
├── tests/
│   ├── test_crawler_csv.py                   # Crawler CSV schema tests
│   ├── test_pipeline.py                      # Leakage-freedom, imputation & full-parity tests
│   └── test_streamlit.py                     # App-to-model parity & automated UI tests
├── ml_pipeline.py                            # Zero-leakage feature engineer & 7-model OOF ensemble
├── train.py                                  # Expanding-window training, evaluation & artifact export
├── build_audited_eda.py & eda_helpers.py     # Reproducible audited EDA generator
├── run_pipeline.py                           # One-command ETL, tests, training & verification runner
├── streamlit_app.py                          # Interactive 4-tab Streamlit dashboard
├── requirements.txt                          # Core ML & Streamlit pinned dependencies
└── requirements-eda.txt                      # Additional notebook execution dependencies for EDA
```

---

## 3. Quickstart & Installation

### Step 1: Environment Setup
```bash
git clone git@github.com:lhd10fls/Real-Estate-Analysis.git
cd Real-Estate-Analysis

python3 -m venv .venv
source .venv/bin/activate       # On Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### Step 2: Launch Interactive Web Application (Works Immediately After Clone)
Because the compressed production model `modelling/model.joblib` (19.27 MB) is included in the repository, you can launch the app right away:
```bash
streamlit run streamlit_app.py
```
The app provides 4 synchronized tabs reading `canonical_all_cleaned.csv` and `modelling/model.joblib`:
1. **Dữ liệu (Data):** Filterable listings table with CSV download and source missingness breakdown.
2. **Phân tích (EDA):** Interactive Plotly distributions, temporal summaries, and coordinate map.
3. **Đánh giá (Evaluation):** Exact independent Month 11 metrics (all 3 transparent scopes), diagnostic plots, and segment error table of the served model.
4. **Dự đoán (Predict):** Single-property valuation (with optional address/road width & automatic hierarchical coordinate fallback) and batch prediction on filtered listings.

### Step 3: Re-run Full Pipeline & Automated Tests (Optional)
```bash
# Rebuilds canonical + monthly folds, runs 14 data tests, retrains models, and runs 8 pipeline/UI tests
python run_pipeline.py

# Or run the 22 unit tests directly without retraining:
python -m unittest discover -s data_preprocessed -p "test_*.py" -v
python -m unittest discover -s tests -v
```

### Step 4: Re-build Audited EDA Notebook (Optional)
`EDA_and_Data_Visualization/eda_data_visualize.ipynb` uses `data/processed/monthly_fold/canonical_all_cleaned.csv` and outputs 13 figures + 20 audit tables under `reports/eda_review/` without touching the model artifact or ML reports:
```bash
pip install -r requirements-eda.txt
python build_audited_eda.py
```

---

## 4. Official Experimental Results (Independent Month 11 Unseen-Group Holdout, $N = 2{,}220$)

All candidate models are trained on `T8–T10` (`N = 7,306`, **zero overlap** with Month 11 candidate groups), selected strictly by expanding-window development CV MAE (`Fold 1 & Fold 2`, full unfiltered scope), and evaluated on the independent Month 11 holdout (`N = 2,220`, containing extreme properties up to 1,250B VND and 10,000 m²):

### Primary Table — Full Unfiltered Market (`100%` coverage, no target filtering)

| Model | Dev CV MAE (F1–F2) | Test MAE (B VND) | Test RMSE (B VND) | Test $R^2$ (Price) | Test Log-$R^2$ | Median AE (B VND) | MdAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Median | 15.00 | 16.63 | 51.45 | -0.065 | -0.029 | 5.37 | 67.59% |
| Ridge (10 core features) | 519.46 | 14.30 | 104.03 | -3.355 | 0.669 | 2.91 | 36.80% |
| Random Forest (10 core features) | 8.29 | 8.44 | 36.39 | 0.467 | 0.819 | 1.82 | 23.49% |
| **SmartRealEstateEnsemble (Selected)** | **6.74** | **6.16** | **24.75** | **0.7535** | **0.8876** | **1.33** | **17.15%** |

### Secondary Scopes — Deployable Area Scope (`area <= 225 m²`, `89.1%`) & Post-Hoc IQR Reference (`<= 39B & <= 225 m²`, `82.8%`)

| Model | Area $\le 225\text{ m}^2$: MAE | Area $\le 225\text{ m}^2$: $R^2$ (Price) | Area $\le 225\text{ m}^2$: MedAE / MdAPE | Post-Hoc IQR Ref: MAE / $R^2$ |
| :--- | :---: | :---: | :---: | :---: |
| Random Forest (10 core features) | 4.48 B | 0.6681 | 1.52 B / 21.53% | 2.95 B / 0.6451 |
| **SmartRealEstateEnsemble (Selected)** | **3.32 B** | **0.8066** | **1.17 B / 15.94%** | **2.19 B / 0.7971** |

### Key Takeaways
- **`SmartRealEstateEnsemble`** (CatBoost RMSE/MAE + LightGBM L2/L1 + XGBoost L2/L1 + ExtraTrees with GroupKFold OOF weights) beats the 10-feature Random Forest baseline across **every single fold and every single scope**: **+0.286** original-scale $R^2$ (`0.467` $\rightarrow$ `0.7535`), **-27.0%** MAE (`8.44B` $\rightarrow$ `6.16B`), **-32.0%** RMSE (`36.39B` $\rightarrow$ `24.75B`), and **$R^2 = 0.8066$** on the deployable residential scope (`area <= 225 m²`, `89.1%` market coverage).
- Note on historical notebooks: `modelling/ridge_regression.ipynb`, `modelling/random_forest.ipynb`, and `modelling/random_forest_xgboost_ensemble.ipynb` are preserved as earlier exploratory baselines; `modelling/advanced_ensemble_pipeline.ipynb` and `reports/metrics.csv` represent the final audited benchmark.
