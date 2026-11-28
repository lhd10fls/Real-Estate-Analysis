"""Reproducible grouped evaluation. Model selection never consults the test set."""
from pathlib import Path
from tempfile import NamedTemporaryFile
import hashlib
import importlib.metadata
import json
import os

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent/'reports'/'.mplconfig'))

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from ml_pipeline import FEATURES, MODEL_NAME, make_model

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'processed'
OUT = ROOT / 'modelling'
REPORT = ROOT / 'reports'


def metrics(y, p):
    return {'mae_billion': float(mean_absolute_error(y, p)),
            'rmse_billion': float(np.sqrt(mean_squared_error(y, p))),
            'within_20_fraction': float(np.mean(np.abs(y-p) <= 0.2*y)),
            'r2_price': float(r2_score(y, p)) if len(y) > 1 else None,
            'median_absolute_error_billion': float(np.median(np.abs(y-p)))}


def load(split):
    x = pd.read_csv(DATA / f'X_{split}.csv')
    y = pd.read_csv(DATA / f'y_{split}.csv')
    assert x.record_id.equals(y.record_id)
    return x.record_id, x[FEATURES], y.price


def price_bands(prices):
    return pd.cut(prices, [-np.inf, 3, 10, 30, np.inf],
                  labels=['<3', '3-10', '10-30', '>=30'], right=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    ids, x, y = load('train')
    manifest = pd.read_csv(DATA/'split_manifest.csv').set_index('record_id')
    groups = manifest.loc[ids, 'candidate_group_id'].to_numpy()
    folds = list(GroupKFold(n_splits=5).split(x, y, groups))
    fold_rows = []
    for k, (a,b) in enumerate(folds):
        assert not set(groups[a]).intersection(groups[b])
        fold_rows.extend({'record_id': ids.iloc[i], 'validation_fold': k} for i in b)
    pd.DataFrame(fold_rows).to_csv(REPORT/'cv_folds.csv', index=False)
    # EDA used for development is confined to training rows.
    x.assign(price=y).describe(include='all').to_csv(REPORT/'train_summary.csv')
    x.isna().mean().rename('missing_fraction').to_csv(REPORT/'train_missingness.csv')
    fig, axes = plt.subplots(1,2,figsize=(11,4))
    axes[0].hist(y, bins=60, color='#277c74'); axes[0].set(xlabel='Asking price (billion VND)',ylabel='Train listings')
    axes[1].hist(np.log1p(y), bins=40,color='#bb6259');axes[1].set(xlabel='log1p(price)',ylabel='Train listings')
    fig.tight_layout();fig.savefig(REPORT/'train_price_distribution.png',dpi=150);plt.close(fig)
    model = make_model()
    cv_scores = []
    for train, valid in folds:
        fold_model = clone(model).fit(x.iloc[train], y.iloc[train])
        cv_scores.append(metrics(y.iloc[valid], fold_model.predict(x.iloc[valid])))
    cv = pd.DataFrame(cv_scores)
    model.fit(x, y)
    test_ids, xt, yt = load('test')
    assert set(groups).isdisjoint(manifest.loc[test_ids, 'candidate_group_id'])
    estimated = model.predict(xt)
    selected = MODEL_NAME
    predictions = pd.DataFrame({'record_id': test_ids, 'actual_price': yt, selected: estimated})
    record = {'model': selected, 'cv_mae': cv.mae_billion.mean(),
              'cv_mae_std': cv.mae_billion.std(ddof=0), 'cv_rmse': cv.rmse_billion.mean(),
              'cv_within_20_fraction': np.average(cv.within_20_fraction,
                                                  weights=[len(valid) for _, valid in folds]),
              **metrics(yt, estimated)}
    artifact = {'model': model, 'name': selected, 'features': FEATURES,
                'target': 'asking_price_billion_vnd', 'returns_original_price': True,
                'weights': dict(zip(model.named_estimators, model.weights)),
                'versions': {k: importlib.metadata.version(k) for k in
                             ['pandas','numpy','scikit-learn','xgboost','joblib','streamlit','plotly','matplotlib']},
                'dataset_hashes': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in DATA.glob('*.csv')}}
    with NamedTemporaryFile(dir=OUT, delete=False) as temporary:
        model_path = Path(temporary.name)
    try:
        joblib.dump(artifact, model_path)
        np.testing.assert_allclose(joblib.load(model_path)['model'].predict(xt), estimated)
        model_path.replace(OUT/'model.joblib')
    finally:
        model_path.unlink(missing_ok=True)
    pd.DataFrame([record]).to_csv(REPORT/'metrics.csv',index=False)
    predictions.to_csv(REPORT/'test_predictions.csv',index=False)
    detail = xt.copy();detail['actual']=yt;detail['predicted']=predictions[selected]
    detail['source']=manifest.loc[test_ids,'source'].to_numpy()
    detail['price_band']=price_bands(yt)
    segments=[]
    for column in ['source','property_type','city_province','price_band']:
        for label,sub in detail.groupby(column,dropna=False,observed=True):
            vals=metrics(sub.actual,sub.predicted)
            segments.append({'dimension':column,'segment':str(label),'count':len(sub),**vals})
    pd.DataFrame(segments).to_csv(REPORT/'segment_errors.csv',index=False)
    detail.insert(0,'record_id',test_ids)
    detail['absolute_error']=(detail.actual-detail.predicted).abs()
    detail.nlargest(30,'absolute_error').to_csv(REPORT/'largest_errors.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].scatter(yt,predictions[selected],s=8,alpha=.4,color='#277c74')
    limit=max(yt.max(),predictions[selected].max());axes[0].plot([0,limit],[0,limit],color='#bb6259')
    axes[0].set(xlabel='Actual (billion VND)',ylabel='Predicted (billion VND)')
    axes[1].scatter(predictions[selected],yt-predictions[selected],s=8,alpha=.4,color='#277c74');axes[1].axhline(0,color='#bb6259')
    axes[1].set(xlabel='Predicted (billion VND)',ylabel='Residual (billion VND)')
    fig.tight_layout();fig.savefig(REPORT/'test_diagnostics.png',dpi=150);plt.close(fig)
    (OUT/'metadata.json').write_text(json.dumps({k:v for k,v in artifact.items() if k!='model'},ensure_ascii=False,indent=2),encoding='utf-8')
if __name__ == '__main__':
    main()
