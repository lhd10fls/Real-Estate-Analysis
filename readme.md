# Vietnamese Real Estate Analysis & Price Prediction

Course: IT4142E – Introduction to Data Science, SoICT, HUST.
Predict **listing asking prices**, in billion VND, from property characteristics and location.
Asking price is not verified transaction price. This is a course project, not an appraisal service.

## Data and source provenance

- `data/raw/`: input CSVs, preserved for audit. The repository includes a Batdongsan crawler.
  The Muaban CSV is inherited input; a reproducible Muaban crawler is not included.
- `data/processed/canonical_all.csv`: standardized, deduplicated source snapshot, 10,173 records.
- `data/processed/monthly_fold/canonical_all_cleaned.csv`: reviewed snapshot used by **both
  Streamlit and EDA**, including the price-unit corrections logged in `price_label_review.csv`.
  Cleaning does not silently remove property types or provinces from descriptive charts.
- Dates supplied in the dataset span August–November 2026; November stops at the 25th.
  Monthly medians describe this sample. They do not establish seasonality or changes in
  the price of the same asset. Source/size/property mix also changes monthly medians.
- Missingness includes explicit `Chưa rõ` values. Missing indicators do not prove MNAR.
  Source coordinates and inherited numeric price units still require source verification.

## Current pipeline

1. `data_preprocessed/rebuild_dataset.py`: raw parsing, units, labels, deduplication,
   candidate groups, URL-conflict quarantine and provenance. The older `X_train.csv` /
   `X_test.csv` exports are legacy grouped splits, **not** the main temporal evaluation.
2. `data_preprocessed/rebuild_monthly_fold.py`: reviewed labels/coordinates and expanding
   windows. Groups found in training are excluded from that validation month.

   | Fold | Train months | Train rows | Evaluation month | Evaluation rows |
   |---|---|---:|---|---:|
   | 1 | August | 1,454 | September | 2,400 |
   | 2 | August–September | 3,915 | October | 3,244 |
   | 3 | August–October | 7,306 | November | 2,220 |

3. `train.py`: compares median baseline, Ridge/RF on 10 core features, seven advanced
   components and their ensemble. Advanced models share the same domain/geospatial
   feature state, GroupKFold OOF KNN/target encoding and log(price/area) target.
   Ridge/RF versus advanced models differs in both estimator and input features.
4. Selection: **lowest mean full-scope MAE on folds 1 and 2 only**. November metrics
   do not choose weights, models or hyperparameters. The temporal holdout has been
   inspected repeatedly during project development, so it is not a fresh external test.
5. `modelling/model.joblib`: the selected fitted model with preprocessing. A selected
   component reuses the fitted ensemble feature state; it does not refit on November.
   `metadata.json` records versions and hashes of the actual monthly input CSVs.
6. Evaluation: exact artifact reload predictions are checked against **every** November
   prediction; `reports/artifact_parity.json` records the result.
7. `build_audited_eda.py`: generates and executes the EDA notebook from the reviewed
   snapshot, with tables, figures, per-chart scope and dataset immutability checks.
8. `streamlit_app.py`: data, EDA, model comparison and single/batch predictions.
   Unknown source is passed as `Unknown` instead of pretending it is Batdongsan.

## Evaluation scopes and units

- `full_unfiltered`: primary, all 2,220 eligible unseen-group November listings.
- `area_scoped`: area bounded using a training-derived IQR fence. Area is available
  before prediction, so this is a deployable subset. Always report its coverage.
- `iqr_reference`: area **and true price** bounded. This is post-hoc descriptive
  reference only; never quote its MAE as full-market accuracy or use it to select a model.

`MAE`, `RMSE`, `MedAE` are in **billion VND**. `MdAPE` is a median percentage error;
`R²` is explained-variance performance relative to a mean baseline, not accuracy percent.

Current results: `reports/metrics.csv`, `monthly_fold_scope_summary.csv`,
`monthly_fold_model_comparison.csv`, `segment_errors.csv`, `largest_errors.csv`.
Read these generated files rather than copying older experiment numbers.

## Run on Windows / PowerShell

Use a separate environment and the pinned versions for the pickle artifact:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

The committed model can be demonstrated without retraining. To rebuild everything:

```powershell
.\.venv\Scripts\python.exe run_pipeline.py
```

Training the nested multi-model OOF pipeline can take considerable time. For EDA only:

```powershell
.\.venv\Scripts\python.exe build_audited_eda.py
```

Checks:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s data_preprocessed -p 'test_*.py' -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Candidate groups are heuristic, not verified property identities. Group separation
reduces known duplicate leakage; it is not a guarantee that every cross-source
relisting has been found. Large errors and questionable price units remain audit targets.
