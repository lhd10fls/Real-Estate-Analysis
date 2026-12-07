"""Unified, leak-free temporal + group-isolated training and evaluation pipeline.

Protocol:
- Expanding-window development CV: Fold 1 (T8 -> T9) and Fold 2 (T8-T9 -> T10),
  strictly group-isolated (train candidate groups disjoint from validation groups).
- Independent final holdout: Fold 3 (T8-T10 -> T11 unseen groups, N=2,220).
- Primary evaluation scope: ALL eligible unseen-group listings (NO target filtering).
- Secondary scopes reported transparently:
    1. Feature-scoped residential (area <= train IQR area bound, ~89% coverage,
       deployable because area is known prior to prediction).
    2. Historical IQR reference scope (price <= train IQR upper & area <= area upper,
       explicitly marked as post-hoc reference scope, never claimed as full-market MAE).
- Single compressed production artifact (`modelling/model.joblib`, <25 MB) is the exact
  Fold-3 evaluated model so App, Tests, and Report share 100% identical parity.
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
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from ml_pipeline import (COMPONENT_LABELS, EXTENDED_OPTIONAL_COLUMNS, FEATURES,
                         FittedComponentRegressor, SmartRealEstateEnsemble, make_model)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'processed'
FOLD_DIR = DATA / 'monthly_fold'
OUT = ROOT / 'modelling'
REPORT = ROOT / 'reports'
ALL_MODEL_INPUT_COLS = FEATURES + EXTENDED_OPTIONAL_COLUMNS


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    abs_err = np.abs(y_true - y_pred)
    return {
        'mae_billion': float(mean_absolute_error(y_true, y_pred)),
        'rmse_billion': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'r2_price': float(r2_score(y_true, y_pred)),
        'r2_log_price': float(r2_score(np.log1p(y_true), np.log1p(np.clip(y_pred, 0.0, None)))),
        'median_absolute_error_billion': float(np.median(abs_err)),
        'mdape_pct': float(np.median(abs_err / y_true) * 100.0),
    }


def load_fold_full(fold_num):
    folder = FOLD_DIR / f'fold_{fold_num}'
    tr = pd.read_csv(folder / 'train_full.csv', low_memory=False)
    va = pd.read_csv(folder / 'validation_full.csv', low_memory=False)
    assert set(tr['candidate_group_id'].dropna()).isdisjoint(set(va['candidate_group_id'].dropna()))
    assert pd.to_datetime(tr['posted_date']).max() < pd.to_datetime(va['posted_date']).min()
    return tr, va


def summarize_development_scores(scope_df):
    """Rank complete candidates using T9/T10 only, irrespective of T11 scores."""
    dev = scope_df[scope_df['fold'].isin([1, 2]) & scope_df['scope'].eq('full_unfiltered')]
    for name, rows in dev.groupby('model'):
        if sorted(rows['fold'].tolist()) != [1, 2]:
            raise ValueError(f'Incomplete or duplicate development folds for {name}')
    if dev.empty or not np.isfinite(dev['mae_billion']).all():
        raise ValueError('Development scores must be nonempty and finite')
    return dev.groupby('model').agg(
        cv_mae=('mae_billion', 'mean'), cv_mae_std=('mae_billion', 'std'),
        cv_med_ae=('median_absolute_error_billion', 'mean'),
        cv_mdape=('mdape_pct', 'mean'), cv_r2_log=('r2_log_price', 'mean'),
    ).reset_index().sort_values(['cv_mae', 'model'])


def fit_and_predict(name, estimator, tr_df, va_df, is_baseline=False, uses_extended=False):
    y_tr = tr_df['price'].to_numpy(dtype=float)
    groups_tr = tr_df['candidate_group_id'].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if is_baseline:
            est = DummyRegressor(strategy='median').fit(np.zeros((len(tr_df), 1)), y_tr)
            pred = est.predict(np.zeros((len(va_df), 1)))
            return est, pred, None
        est = clone(estimator)
        if uses_extended:
            in_cols = [c for c in ALL_MODEL_INPUT_COLS if c in tr_df.columns]
            est.fit(tr_df[in_cols], y_tr, groups=groups_tr)
            comps = est.predict_components(va_df[in_cols]) if hasattr(est, 'predict_components') else None
            pred = comps['ensemble'] if comps is not None else est.predict(va_df[in_cols])
            return est, pred, comps
        est.fit(tr_df[FEATURES], y_tr)
        pred = est.predict(va_df[FEATURES])
        return est, pred, None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)

    # Remove legacy duplicate artifact if present so only one canonical model exists.
    legacy_artifact = OUT / 'advanced_ensemble_monthly_fold.joblib'
    if legacy_artifact.exists():
        legacy_artifact.unlink()

    fold_summary = pd.read_csv(FOLD_DIR / 'fold_summary.csv').set_index('fold')
    folds = {i: load_fold_full(i) for i in (1, 2, 3)}

    # Export train-only summary diagnostics for Fold 3 (T8-T10 development set)
    tr3, va3 = folds[3]
    tr3[FEATURES].assign(price=tr3['price']).describe(include='all').to_csv(REPORT / 'train_summary.csv')
    tr3[FEATURES].isna().mean().rename('missing_fraction').to_csv(REPORT / 'train_missingness.csv')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(tr3['price'].clip(upper=100), bins=60, color='#277c74')
    axes[0].set(xlabel='Asking price clipped at 100B (billion VND)', ylabel='Train listings (T8-T10)')
    axes[1].hist(np.log1p(tr3['price']), bins=40, color='#bb6259')
    axes[1].set(xlabel='log1p(price)', ylabel='Train listings (T8-T10)')
    fig.tight_layout()
    fig.savefig(REPORT / 'train_price_distribution.png', dpi=150)
    plt.close(fig)

    candidates = [
        ('Baseline median', DummyRegressor(strategy='median'), True, False),
        ('Ridge (10 core features)', make_model(Ridge(solver='lsqr', alpha=100.0), scale=True), False, False),
        ('Random Forest (10 core features)', make_model(RandomForestRegressor(
            n_estimators=160, max_depth=24, min_samples_leaf=2, max_features=1.0, random_state=42, n_jobs=-1
        )), False, False),
        ('SmartRealEstateEnsemble', SmartRealEstateEnsemble(
            n_oof_splits=5, random_state=42, use_sample_weights=True
        ), False, True),
    ]

    all_scope_rows = []
    component_rows = []
    fold3_models = {}
    fold3_preds = pd.DataFrame({
        'record_id': va3['record_id'].to_numpy(),
        'actual_price': va3['price'].to_numpy(dtype=float),
    })
    fold_weights = {}
    monthly_pred_frames = []

    print('=== LEAK-FREE EXPANDING-WINDOW EVALUATION (GROUP-ISOLATED, FULL + SCOPED) ===', flush=True)
    for name, est_proto, is_base, uses_ext in candidates:
        print(f'\nEvaluating {name} across 3 chronological group-isolated folds...', flush=True)
        for fold_num in (1, 2, 3):
            tr_df, va_df = folds[fold_num]
            bounds = json.loads(fold_summary.loc[f'fold_{fold_num}', 'iqr_bounds'])
            area_upper = bounds['area']['upper']
            price_upper = bounds['price']['upper']

            fitted, pred, comps = fit_and_predict(name, est_proto, tr_df, va_df, is_base, uses_ext)
            assert np.isfinite(pred).all() and (pred > 0).all()

            y_va = va_df['price'].to_numpy(dtype=float)
            mask_full = np.ones(len(va_df), dtype=bool)
            mask_area = (va_df['area'] <= area_upper).to_numpy()
            mask_iqr = ((va_df['area'] <= area_upper) & (va_df['price'] <= price_upper)).to_numpy()

            scopes = [
                ('full_unfiltered', mask_full, f'All eligible unseen-group listings (N={mask_full.sum()})'),
                ('area_scoped', mask_area, f'Feature-scoped area <= {area_upper:.1f} m2 (deployable, N={mask_area.sum()})'),
                ('iqr_reference', mask_iqr, f'Post-hoc IQR reference price <= {price_upper:.1f}B & area <= {area_upper:.1f}m2 (N={mask_iqr.sum()})'),
            ]
            for scope_key, mask, scope_desc in scopes:
                m = compute_metrics(y_va[mask], pred[mask])
                all_scope_rows.append({
                    'fold': fold_num,
                    'model': name,
                    'scope': scope_key,
                    'scope_description': scope_desc,
                    'train_rows': len(tr_df),
                    'validation_rows': int(mask.sum()),
                    'coverage_pct': round(float(mask.mean() * 100.0), 2),
                    **m,
                })

            if comps is not None:
                fold_weights[f'fold_{fold_num}'] = fitted.weights_
                for comp_name, comp_pred in comps.items():
                    for scope_key, mask, _ in scopes:
                        cm = compute_metrics(y_va[mask], comp_pred[mask])
                        if comp_name != 'ensemble':
                            all_scope_rows.append({
                                'fold': fold_num, 'model': COMPONENT_LABELS[comp_name],
                                'scope': scope_key,
                                'scope_description': next(desc for key, _, desc in scopes if key == scope_key),
                                'train_rows': len(tr_df), 'validation_rows': int(mask.sum()),
                                'coverage_pct': round(float(mask.mean() * 100.0), 2), **cm,
                            })
                        component_rows.append({
                            'fold': fold_num,
                            'model': comp_name,
                            'scope': scope_key,
                            'train_rows': len(tr_df),
                            'validation_rows': int(mask.sum()),
                            'coverage_pct': round(float(mask.mean() * 100.0), 2),
                            'MAE': cm['mae_billion'],
                            'RMSE': cm['rmse_billion'],
                            'R2': cm['r2_price'],
                            'R2_log': cm['r2_log_price'],
                            'MedAE': cm['median_absolute_error_billion'],
                            'MdAPE': cm['mdape_pct'],
                        })
                monthly_pred_frames.append(pd.DataFrame({
                    'fold': fold_num,
                    'model': name,
                    'record_id': va_df['record_id'].to_numpy(),
                    'actual_price': y_va,
                    'predicted_price': pred,
                    'in_area_scope': mask_area,
                    'in_iqr_reference': mask_iqr,
                }))

            if fold_num == 3:
                fold3_models[name] = fitted
                fold3_preds[name] = pred
                if comps is not None:
                    for component, label in COMPONENT_LABELS.items():
                        fold3_models[label] = FittedComponentRegressor(fitted, component)
                        fold3_preds[label] = comps[component]

            m_full = [r for r in all_scope_rows if r['fold'] == fold_num and r['model'] == name and r['scope'] == 'full_unfiltered'][0]
            m_area = [r for r in all_scope_rows if r['fold'] == fold_num and r['model'] == name and r['scope'] == 'area_scoped'][0]
            m_iqr = [r for r in all_scope_rows if r['fold'] == fold_num and r['model'] == name and r['scope'] == 'iqr_reference'][0]
            print(
                f"  Fold {fold_num} | FULL: MAE={m_full['mae_billion']:.2f}B, MedAE={m_full['median_absolute_error_billion']:.2f}B, MdAPE={m_full['mdape_pct']:.1f}%, LogR2={m_full['r2_log_price']:.4f}"
                f" | AREA<={area_upper:.0f}m2: MAE={m_area['mae_billion']:.2f}B, MedAE={m_area['median_absolute_error_billion']:.2f}B"
                f" | IQR ref: MAE={m_iqr['mae_billion']:.2f}B, R2={m_iqr['r2_price']:.4f}",
                flush=True,
            )

    scope_df = pd.DataFrame(all_scope_rows)
    comp_df = pd.DataFrame(component_rows)
    scope_df.to_csv(REPORT / 'monthly_fold_scope_summary.csv', index=False)
    comp_df.to_csv(REPORT / 'monthly_fold_model_comparison.csv', index=False)
    comp_df[comp_df['scope'] == 'iqr_reference'].to_csv(
        REPORT / 'rf_xgboost_ensemble_monthly_fold_coordinates_metrics.csv', index=False
    )
    pd.concat(monthly_pred_frames, ignore_index=True).to_csv(
        REPORT / 'rf_xgboost_ensemble_monthly_fold_coordinates_predictions.csv', index=False
    )

    # Model selection strictly on development folds (Fold 1 & Fold 2) FULL unfiltered MAE!
    dev_summary = summarize_development_scores(scope_df)

    holdout_full = scope_df[(scope_df['fold'] == 3) & (scope_df['scope'] == 'full_unfiltered')].set_index('model')
    holdout_area = scope_df[(scope_df['fold'] == 3) & (scope_df['scope'] == 'area_scoped')].set_index('model')
    holdout_iqr = scope_df[(scope_df['fold'] == 3) & (scope_df['scope'] == 'iqr_reference')].set_index('model')

    metrics_records = []
    for _, row in dev_summary.iterrows():
        m_name = row['model']
        hf = holdout_full.loc[m_name]
        ha = holdout_area.loc[m_name]
        hi = holdout_iqr.loc[m_name]
        metrics_records.append({
            'model': m_name,
            'dev_cv_mae_full': float(row['cv_mae']),
            'dev_cv_med_ae_full': float(row['cv_med_ae']),
            'dev_cv_mdape_full': float(row['cv_mdape']),
            'test_full_mae_billion': float(hf['mae_billion']),
            'test_full_rmse_billion': float(hf['rmse_billion']),
            'test_full_r2_price': float(hf['r2_price']),
            'test_full_r2_log': float(hf['r2_log_price']),
            'test_full_med_ae_billion': float(hf['median_absolute_error_billion']),
            'test_full_mdape_pct': float(hf['mdape_pct']),
            'test_area_scoped_mae_billion': float(ha['mae_billion']),
            'test_area_scoped_med_ae_billion': float(ha['median_absolute_error_billion']),
            'test_area_scoped_mdape_pct': float(ha['mdape_pct']),
            'test_iqr_ref_mae_billion': float(hi['mae_billion']),
            'test_iqr_ref_r2_price': float(hi['r2_price']),
        })
    metrics_table = pd.DataFrame(metrics_records).sort_values('dev_cv_mae_full')
    selected = str(metrics_table.iloc[0]['model'])
    selected_model = fold3_models[selected]
    selected_weights = getattr(selected_model, 'weights_', {})

    (OUT / 'selection.json').write_text(
        json.dumps({
            'selected': selected,
            'criterion': 'minimum development expanding-window (Fold 1-2) MAE on full unfiltered group-isolated validation',
            'holdout_fold': 'fold_3 (train T8-T10 -> independent test T11 unseen groups)',
            'ensemble_weights_by_fold': fold_weights,
            'selected_artifact_weights': selected_weights,
        }, indent=2),
        encoding='utf-8',
    )

    # Save ONE single compressed production artifact (<25 MB, exact Fold-3 evaluated model!)
    pkgs = ['pandas', 'numpy', 'scikit-learn', 'catboost', 'lightgbm', 'xgboost',
            'joblib', 'streamlit', 'plotly', 'matplotlib', 'nbformat', 'nbclient', 'ipykernel']
    versions = {k: importlib.metadata.version(k) for k in pkgs}
    in_cols_used = [c for c in ALL_MODEL_INPUT_COLS if c in tr3.columns]
    artifact = {
        'model': selected_model,
        'name': selected,
        'features': FEATURES,
        'input_columns': in_cols_used,
        'evaluation_protocol': 'Chronological expanding-window + strict GroupKFold isolation (trained on T8-T10, evaluated on independent T11 unseen groups)',
        'target': 'asking_price_billion_vnd',
        'returns_original_price': True,
        'baseline': selected == 'Baseline median',
        'params': {'component': getattr(selected_model, 'component', None),
                   'ensemble_weights': selected_weights},
        'versions': versions,
        'dataset_hashes': {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(DATA.rglob('*.csv'))},
    }
    joblib.dump(artifact, OUT / 'model.joblib', compress=3)
    size_mb = (OUT / 'model.joblib').stat().st_size / (1024 * 1024)
    print(f'\nSaved single compressed artifact: modelling/model.joblib ({size_mb:.2f} MB)', flush=True)

    # Verify exact reload parity on Month 11 independent holdout
    loaded = joblib.load(OUT / 'model.joblib')
    probe = va3[in_cols_used]
    np.testing.assert_allclose(loaded['model'].predict(probe), fold3_preds[selected].to_numpy(), rtol=1e-6)
    (REPORT / 'artifact_parity.json').write_text(json.dumps({
        'model': selected, 'rows_checked': len(probe), 'all_predictions_match': True,
        'rtol': 1e-6,
    }, indent=2), encoding='utf-8')

    metrics_table.to_csv(REPORT / 'metrics.csv', index=False)
    fold3_preds.to_csv(REPORT / 'test_predictions.csv', index=False)

    # Detailed segment errors on FULL unfiltered Month 11 holdout
    detail = va3[['record_id', 'source', *FEATURES]].copy()
    detail['actual'] = va3['price'].to_numpy(dtype=float)
    detail['predicted'] = fold3_preds[selected].to_numpy(dtype=float)
    detail['price_band'] = pd.cut(detail['actual'], [-np.inf, 3, 10, 30, np.inf], labels=['<3B', '3-10B', '10-30B', '>30B'], right=False)
    segments = []
    for column in ['source', 'property_type', 'city_province', 'price_band']:
        for label, sub in detail.groupby(column, dropna=False, observed=True):
            vals = compute_metrics(sub['actual'], sub['predicted']) if len(sub) > 1 else {
                'mae_billion': float(abs(sub['actual'].iloc[0] - sub['predicted'].iloc[0])),
                'rmse_billion': float(abs(sub['actual'].iloc[0] - sub['predicted'].iloc[0])),
                'r2_price': None,
                'r2_log_price': None,
                'median_absolute_error_billion': float(abs(sub['actual'].iloc[0] - sub['predicted'].iloc[0])),
                'mdape_pct': float(abs(sub['actual'].iloc[0] - sub['predicted'].iloc[0]) / sub['actual'].iloc[0] * 100.0),
            }
            segments.append({'dimension': column, 'segment': str(label), 'count': len(sub), **vals})
    pd.DataFrame(segments).to_csv(REPORT / 'segment_errors.csv', index=False)

    detail['absolute_error'] = (detail['actual'] - detail['predicted']).abs()
    detail.nlargest(30, 'absolute_error').to_csv(REPORT / 'largest_errors.csv', index=False)

    # Diagnostic plot 1: Independent Month 11 Holdout (Full Log-Log + Residential <= 225 m2)
    f3_bounds = json.loads(fold_summary.loc['fold_3', 'iqr_bounds'])
    area_cap = f3_bounds['area']['upper']
    mask_res = detail['area'] <= area_cap

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].scatter(np.log1p(detail['actual']), np.log1p(detail['predicted']), s=10, alpha=0.35, color='#277c74')
    lo_hi = [0, max(np.log1p(detail['actual']).max(), np.log1p(detail['predicted']).max())]
    axes[0].plot(lo_hi, lo_hi, color='#bb6259', linestyle='--', linewidth=1.6)
    axes[0].set(
        xlabel='log1p(Actual Price, Billion VND)',
        ylabel='log1p(Predicted Price, Billion VND)',
        title=f'Month 11 Full Holdout (N={len(detail):,}, Log-R²={holdout_full.loc[selected, "r2_log_price"]:.4f})',
    )
    axes[0].grid(True, linestyle='--', alpha=0.4)

    res_sub = detail.loc[mask_res]
    axes[1].scatter(res_sub['actual'].clip(upper=60), res_sub['predicted'].clip(upper=60), s=10, alpha=0.35, color='#2b7bba')
    axes[1].plot([0, 60], [0, 60], color='#bb6259', linestyle='--', linewidth=1.6)
    axes[1].set(
        xlabel='Actual Price (Billion VND, clipped at 60B for view)',
        ylabel='Predicted Price (Billion VND)',
        title=f'Residential Scope area <= {area_cap:.0f}m² (N={len(res_sub):,}, MedAE={holdout_area.loc[selected, "median_absolute_error_billion"]:.2f}B)',
    )
    axes[1].grid(True, linestyle='--', alpha=0.4)
    fig.tight_layout()
    fig.savefig(REPORT / 'test_diagnostics.png', dpi=150)
    plt.close(fig)

    # Diagnostic plot 2: Expanding-window model comparison across all 3 folds (Full MedAE + IQR Reference R2)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    x_pos = np.arange(3)
    w = 0.25
    plot_models = [
        ('Ridge (10 core features)', '#b0b8c1'),
        ('Random Forest (10 core features)', '#e09f3e'),
        ('SmartRealEstateEnsemble', '#277c74'),
    ]
    for idx_m, (m_label, col) in enumerate(plot_models):
        sub_f = scope_df[(scope_df['model'] == m_label) & (scope_df['scope'] == 'full_unfiltered')].sort_values('fold')
        axes[0].bar(x_pos + (idx_m - 1) * w, sub_f['median_absolute_error_billion'], width=w, label=m_label, color=col, edgecolor='black')
        sub_iqr = scope_df[(scope_df['model'] == m_label) & (scope_df['scope'] == 'iqr_reference')].sort_values('fold')
        axes[1].bar(x_pos + (idx_m - 1) * w, sub_iqr['r2_price'], width=w, label=m_label, color=col, edgecolor='black')

    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(['Fold 1 (T8→T9)', 'Fold 2 (T8-9→T10)', 'Fold 3 (T8-10→T11)'])
    axes[0].set_ylabel('Median AE (Billion VND)')
    axes[0].set_title('Primary Full Unfiltered Scope: Median AE')
    axes[0].legend(fontsize=8)
    axes[0].grid(axis='y', linestyle='--', alpha=0.5)

    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(['Fold 1', 'Fold 2', 'Fold 3'])
    axes[1].set_ylim(0.50, 0.90)
    axes[1].set_ylabel('R² Score')
    axes[1].set_title('Secondary Post-Hoc IQR Scope: R²')
    axes[1].legend(fontsize=8)
    axes[1].grid(axis='y', linestyle='--', alpha=0.5)

    iqr_f3 = detail.loc[(detail['area'] <= area_cap) & (detail['actual'] <= f3_bounds['price']['upper'])]
    axes[2].scatter(iqr_f3['actual'], iqr_f3['predicted'], s=10, alpha=0.35, color='#277c74')
    lim = max(iqr_f3['actual'].max(), iqr_f3['predicted'].max())
    axes[2].plot([0, lim], [0, lim], color='#bb6259', linestyle='--', linewidth=1.6)
    axes[2].set(
        xlabel='Actual Price (Billion VND)',
        ylabel='Predicted Price (Billion VND)',
        title=f'Fold 3 IQR Ref (N={len(iqr_f3):,}, R²={holdout_iqr.loc[selected, "r2_price"]:.4f})',
    )
    axes[2].grid(True, linestyle='--', alpha=0.4)
    fig.tight_layout()
    fig.savefig(REPORT / 'monthly_fold_diagnostics.png', dpi=150)
    plt.close(fig)

    (OUT / 'metadata.json').write_text(
        json.dumps({k: v for k, v in artifact.items() if k != 'model'}, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    (ROOT / 'requirements.txt').write_text(
        '\n'.join(f'{k}=={v}' for k, v in versions.items()) + '\n',
        encoding='utf-8',
    )

    print('\n=== FINAL UNIFIED MODEL COMPARISON ===', flush=True)
    print(metrics_table.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
