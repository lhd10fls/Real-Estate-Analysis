"""Reproducible grouped holdout & monthly expanding-window training and evaluation pipeline.

Model selection strictly uses cross-validation MAE on the original billion-VND scale
and never consults the holdout test set.
"""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import warnings

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / 'reports' / '.mplconfig'))

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from ml_pipeline import FEATURES, SmartRealEstateEnsemble, make_model

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'processed'
FOLD_DIR = DATA / 'monthly_fold'
OUT = ROOT / 'modelling'
REPORT = ROOT / 'reports'


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    abs_err = np.abs(y_true - y_pred)
    return {
        'mae_billion': float(mean_absolute_error(y_true, y_pred)),
        'rmse_billion': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'r2_price': float(r2_score(y_true, y_pred)),
        'median_absolute_error_billion': float(np.median(abs_err)),
        'mdape_pct': float(np.median(abs_err / y_true) * 100.0),
    }


def load_split(split):
    x = pd.read_csv(DATA / f'X_{split}.csv')
    y = pd.read_csv(DATA / f'y_{split}.csv')
    assert x.record_id.equals(y.record_id)
    return x.record_id, x, y.price


def evaluate_group_cv(estimator, X_df, y_series, folds, is_baseline=False):
    maes, rmses, r2s = [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for tr_idx, va_idx in folds:
            if is_baseline:
                est = DummyRegressor(strategy='median')
                est.fit(np.zeros((len(tr_idx), 1)), y_series.iloc[tr_idx])
                pred = est.predict(np.zeros((len(va_idx), 1)))
            else:
                from sklearn.base import clone
                est = clone(estimator)
                est.fit(X_df.iloc[tr_idx], y_series.iloc[tr_idx])
                pred = est.predict(X_df.iloc[va_idx])
            m = compute_metrics(y_series.iloc[va_idx], pred)
            maes.append(m['mae_billion'])
            rmses.append(m['rmse_billion'])
            r2s.append(m['r2_price'])
    return {
        'cv_mae': float(np.mean(maes)),
        'cv_mae_std': float(np.std(maes)),
        'cv_rmse': float(np.mean(rmses)),
        'cv_rmse_std': float(np.std(rmses)),
        'cv_r2': float(np.mean(r2s)),
        'cv_r2_std': float(np.std(r2s)),
    }


def run_monthly_expanding_window():
    """Train and evaluate SmartRealEstateEnsemble on the 3 cleaned monthly folds."""
    if not (FOLD_DIR / 'fold_1' / 'train.csv').is_file():
        print('Monthly fold directory not found; skipping monthly expanding-window evaluation.', flush=True)
        return None

    print('\n=== MONTHLY EXPANDING-WINDOW EVALUATION (FULL GEOSPATIAL + DOMAIN FEATURES) ===', flush=True)
    metric_rows = []
    pred_frames = []
    fold_weights = {}

    for fold_num in (1, 2, 3):
        tr = pd.read_csv(FOLD_DIR / f'fold_{fold_num}' / 'train.csv', low_memory=False)
        va = pd.read_csv(FOLD_DIR / f'fold_{fold_num}' / 'validation.csv', low_memory=False)
        ens = SmartRealEstateEnsemble(n_oof_splits=5, random_state=42, use_sample_weights=True)
        ens.fit(tr, tr['price'])
        fold_weights[f'fold_{fold_num}'] = ens.weights_
        comps = ens.predict_components(va)
        y_va = va['price'].to_numpy(dtype=float)

        for model_name, pred in comps.items():
            m = compute_metrics(y_va, pred)
            metric_rows.append({
                'fold': fold_num,
                'model': model_name,
                'train_rows': len(tr),
                'validation_rows': len(va),
                'MAE': m['mae_billion'],
                'RMSE': m['rmse_billion'],
                'R2': m['r2_price'],
                'MedAE': m['median_absolute_error_billion'],
                'MdAPE': m['mdape_pct'],
            })
            if model_name in ('lgbm_l2', 'xgb_l2', 'catboost_rmse', 'extratrees', 'ensemble'):
                pred_frames.append(pd.DataFrame({
                    'fold': fold_num,
                    'model': 'SmartRealEstateEnsemble' if model_name == 'ensemble' else model_name,
                    'record_id': va['record_id'].to_numpy(),
                    'actual_price': y_va,
                    'predicted_price': pred,
                }))
        ens_m = [r for r in metric_rows if r['fold'] == fold_num and r['model'] == 'ensemble'][0]
        print(
            f"Fold {fold_num} (train={len(tr):,}, val={len(va):,}) | "
            f"Ensemble MAE={ens_m['MAE']:.3f}B, RMSE={ens_m['RMSE']:.3f}B, "
            f"R2={ens_m['R2']:.4f}, MedAE={ens_m['MedAE']:.3f}B, MdAPE={ens_m['MdAPE']:.2f}%",
            flush=True,
        )

    metrics_df = pd.DataFrame(metric_rows)
    preds_df = pd.concat(pred_frames, ignore_index=True)

    metrics_df.to_csv(REPORT / 'monthly_fold_model_comparison.csv', index=False)
    metrics_df.to_csv(REPORT / 'rf_xgboost_ensemble_monthly_fold_coordinates_metrics.csv', index=False)
    preds_df.to_csv(REPORT / 'rf_xgboost_ensemble_monthly_fold_coordinates_predictions.csv', index=False)

    # Refit production geospatial ensemble on deduplicated union of monthly folds
    all_fold_rows = pd.concat(
        [pd.read_csv(FOLD_DIR / f'fold_{i}' / p, low_memory=False)
         for i in (1, 2, 3) for p in ('train.csv', 'validation.csv')],
        ignore_index=True,
    ).drop_duplicates('record_id').reset_index(drop=True)
    full_geo_ens = SmartRealEstateEnsemble(n_oof_splits=5, random_state=42, use_sample_weights=True)
    full_geo_ens.fit(all_fold_rows, all_fold_rows['price'])
    joblib.dump(
        {
            'model': full_geo_ens,
            'name': 'SmartRealEstateEnsemble (Geospatial + Domain)',
            'weights_by_fold': fold_weights,
            'full_fit_weights': full_geo_ens.weights_,
            'returns_original_price': True,
        },
        OUT / 'advanced_ensemble_monthly_fold.joblib',
    )

    # Diagnostic figure comparing upgraded ensemble vs previous baseline across folds
    ens_only = metrics_df[metrics_df['model'] == 'ensemble'].sort_values('fold')
    ens_preds_f3 = preds_df[(preds_df['fold'] == 3) & (preds_df['model'] == 'SmartRealEstateEnsemble')]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    # Panel 1: Fold-by-fold MAE comparison vs old team baseline (2.892, 2.574, 2.406)
    old_mae = [2.8916, 2.5743, 2.4060]
    x_pos = np.arange(3)
    w = 0.35
    axes[0].bar(x_pos - w / 2, old_mae, width=w, label='Old RF+XGB (75/25)', color='#b0b8c1', edgecolor='black')
    axes[0].bar(x_pos + w / 2, ens_only['MAE'].to_numpy(), width=w, label='Upgraded Ensemble', color='#277c74', edgecolor='black')
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(['Fold 1 (T8->T9)', 'Fold 2 (T8-9->T10)', 'Fold 3 (T8-10->T11)'])
    axes[0].set_ylabel('MAE (Billion VND)')
    axes[0].set_title('Monthly Fold MAE: Before vs After')
    axes[0].legend()
    axes[0].grid(axis='y', linestyle='--', alpha=0.5)

    # Panel 2: Fold-by-fold R2 comparison vs old team baseline (0.7315, 0.7803, 0.7933)
    old_r2 = [0.7315, 0.7803, 0.7933]
    axes[1].bar(x_pos - w / 2, old_r2, width=w, label='Old RF+XGB (75/25)', color='#b0b8c1', edgecolor='black')
    axes[1].bar(x_pos + w / 2, ens_only['R2'].to_numpy(), width=w, label='Upgraded Ensemble', color='#2b7bba', edgecolor='black')
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(['Fold 1', 'Fold 2', 'Fold 3'])
    axes[1].set_ylim(0.65, 0.88)
    axes[1].set_ylabel('R² Score')
    axes[1].set_title('Monthly Fold R²: Before vs After')
    axes[1].legend()
    axes[1].grid(axis='y', linestyle='--', alpha=0.5)

    # Panel 3: Fold 3 Actual vs Predicted scatter
    axes[2].scatter(ens_preds_f3['actual_price'], ens_preds_f3['predicted_price'], s=10, alpha=0.35, color='#277c74')
    lim = max(ens_preds_f3['actual_price'].max(), ens_preds_f3['predicted_price'].max())
    axes[2].plot([0, lim], [0, lim], color='#bb6259', linewidth=1.8, linestyle='--')
    axes[2].set_xlabel('Actual Price (Billion VND)')
    axes[2].set_ylabel('Predicted Price (Billion VND)')
    axes[2].set_title(f"Fold 3 Actual vs Predicted (R²={ens_only.iloc[2]['R2']:.4f})")
    axes[2].grid(True, linestyle='--', alpha=0.4)

    fig.tight_layout()
    fig.savefig(REPORT / 'monthly_fold_diagnostics.png', dpi=150)
    plt.close(fig)

    summary = metrics_df.groupby('model')[['MAE', 'RMSE', 'R2', 'MedAE', 'MdAPE']].mean().sort_values('MAE')
    print('\nMonthly Expanding-Window 3-Fold Mean Summary:', flush=True)
    print(summary.round(4).to_string(), flush=True)
    return {'summary': summary.to_dict(orient='index'), 'fold_weights': fold_weights}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)

    # Part A: Group-Isolated Holdout Pipeline (Production 10-feature model for Streamlit)
    print('=== GROUP-ISOLATED HOLDOUT EVALUATION (10 CORE FEATURES) ===', flush=True)
    ids, x, y = load_split('train')
    manifest = pd.read_csv(DATA / 'split_manifest.csv').set_index('record_id')
    groups_train = manifest.loc[ids, 'candidate_group_id'].to_numpy()
    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(x, y, groups=groups_train))

    pd.DataFrame([
        {'record_id': ids.iloc[i], 'validation_fold': fi + 1}
        for fi, (_, va_idx) in enumerate(folds) for i in va_idx
    ]).to_csv(REPORT / 'cv_folds.csv', index=False)

    features = x[FEATURES]
    features.assign(price=y).describe(include='all').to_csv(REPORT / 'train_summary.csv')
    features.isna().mean().rename('missing_fraction').to_csv(REPORT / 'train_missingness.csv')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(y, bins=60, color='#277c74')
    axes[0].set(xlabel='Asking price (billion VND)', ylabel='Train listings')
    axes[1].hist(np.log1p(y), bins=40, color='#bb6259')
    axes[1].set(xlabel='log1p(price)', ylabel='Train listings')
    fig.tight_layout()
    fig.savefig(REPORT / 'train_price_distribution.png', dpi=150)
    plt.close(fig)

    candidates = [
        ('Baseline median', DummyRegressor(strategy='median'), True),
        ('Ridge', make_model(Ridge(solver='lsqr', alpha=100.0), scale=True), False),
        ('Random Forest', make_model(RandomForestRegressor(
            n_estimators=160, max_depth=24, min_samples_leaf=2, max_features=1.0, random_state=42, n_jobs=-1
        )), False),
        ('SmartRealEstateEnsemble', SmartRealEstateEnsemble(
            n_oof_splits=5, random_state=42, use_sample_weights=True
        ), False),
    ]

    records = []
    fitted_models = {}
    for name, estimator, is_base in candidates:
        print(f'Evaluating {name} (5 grouped folds)...', flush=True)
        cv_stats = evaluate_group_cv(estimator, features, y, folds, is_baseline=is_base)
        records.append({'model': name, **cv_stats})
        print(f"  CV MAE={cv_stats['cv_mae']:.3f} +/- {cv_stats['cv_mae_std']:.3f} | CV R2={cv_stats['cv_r2']:.4f}", flush=True)

        # Fit on full training split
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if is_base:
                est_full = DummyRegressor(strategy='median').fit(np.zeros((len(features), 1)), y)
            else:
                from sklearn.base import clone
                est_full = clone(estimator).fit(features, y)
        fitted_models[name] = est_full

    selected = min(records, key=lambda r: r['cv_mae'])['model']
    selected_weights = getattr(fitted_models[selected], 'weights_', {})
    (OUT / 'selection.json').write_text(
        json.dumps({
            'selected': selected,
            'criterion': 'minimum 5-fold GroupKFold CV MAE, original price scale',
            'ensemble_weights': selected_weights,
        }, indent=2),
        encoding='utf-8',
    )

    test_ids, xt, yt = load_split('test')
    assert not set(groups_train).intersection(set(manifest.loc[test_ids, 'candidate_group_id']))

    predictions = pd.DataFrame({'record_id': test_ids, 'actual_price': yt})
    for row in records:
        name = row['model']
        est = fitted_models[name]
        pred = est.predict(np.zeros((len(xt), 1)) if name == 'Baseline median' else xt[FEATURES])
        assert np.isfinite(pred).all()
        row.update(compute_metrics(yt, pred))
        predictions[name] = pred

    pkgs = ['pandas', 'numpy', 'scikit-learn', 'catboost', 'lightgbm', 'xgboost', 'joblib', 'streamlit', 'plotly', 'matplotlib']
    versions = {k: importlib.metadata.version(k) for k in pkgs}
    artifact = {
        'model': fitted_models[selected],
        'name': selected,
        'features': FEATURES,
        'target': 'asking_price_billion_vnd',
        'returns_original_price': True,
        'baseline': selected == 'Baseline median',
        'params': {'ensemble_weights': selected_weights},
        'versions': versions,
        'dataset_hashes': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(DATA.glob('*.csv'))},
    }
    joblib.dump(artifact, OUT / 'model.joblib')

    loaded = joblib.load(OUT / 'model.joblib')
    probe = np.zeros((5, 1)) if artifact['baseline'] else xt[FEATURES].iloc[:5]
    np.testing.assert_allclose(loaded['model'].predict(probe), fitted_models[selected].predict(probe))

    pd.DataFrame(records).to_csv(REPORT / 'metrics.csv', index=False)
    predictions.to_csv(REPORT / 'test_predictions.csv', index=False)

    detail = xt[FEATURES].copy()
    detail['actual'] = yt
    detail['predicted'] = predictions[selected]
    detail['source'] = manifest.loc[test_ids, 'source'].to_numpy()
    detail['price_band'] = pd.cut(yt, [-np.inf, 3, 10, 30, np.inf], labels=['<3', '3-10', '10-30', '>30'], right=False)
    segments = []
    for column in ['source', 'property_type', 'city_province', 'price_band']:
        for label, sub in detail.groupby(column, dropna=False, observed=True):
            vals = compute_metrics(sub.actual, sub.predicted) if len(sub) > 1 else {
                'mae_billion': float(abs(sub.actual.iloc[0] - sub.predicted.iloc[0])),
                'rmse_billion': float(abs(sub.actual.iloc[0] - sub.predicted.iloc[0])),
                'r2_price': None,
                'median_absolute_error_billion': float(abs(sub.actual.iloc[0] - sub.predicted.iloc[0])),
                'mdape_pct': float(abs(sub.actual.iloc[0] - sub.predicted.iloc[0]) / sub.actual.iloc[0] * 100.0),
            }
            segments.append({'dimension': column, 'segment': str(label), 'count': len(sub), **vals})
    pd.DataFrame(segments).to_csv(REPORT / 'segment_errors.csv', index=False)

    detail.insert(0, 'record_id', test_ids)
    detail['absolute_error'] = (detail.actual - detail.predicted).abs()
    detail.nlargest(30, 'absolute_error').to_csv(REPORT / 'largest_errors.csv', index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(yt, predictions[selected], s=8, alpha=0.4, color='#277c74')
    limit = max(yt.max(), predictions[selected].max())
    axes[0].plot([0, limit], [0, limit], color='#bb6259')
    axes[0].set(xlabel='Actual (billion VND)', ylabel='Predicted (billion VND)', title=f'{selected}: Actual vs Predicted')
    axes[1].scatter(predictions[selected], yt - predictions[selected], s=8, alpha=0.4, color='#277c74')
    axes[1].axhline(0, color='#bb6259')
    axes[1].set(xlabel='Predicted (billion VND)', ylabel='Residual (billion VND)', title='Residuals')
    fig.tight_layout()
    fig.savefig(REPORT / 'test_diagnostics.png', dpi=150)
    plt.close(fig)

    (OUT / 'metadata.json').write_text(
        json.dumps({k: v for k, v in artifact.items() if k != 'model'}, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    (ROOT / 'requirements.txt').write_text(
        '\n'.join(f'{k}=={v}' for k, v in versions.items()) + '\n',
        encoding='utf-8',
    )
    print('\nSelected Production Model:', selected, flush=True)
    print(pd.DataFrame(records).to_string(index=False), flush=True)

    # Part B: Monthly Expanding-Window Evaluation (Full Geospatial + Domain Features)
    run_monthly_expanding_window()


if __name__ == '__main__':
    main()
