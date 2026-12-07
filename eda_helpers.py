"""Descriptive EDA helpers. Never impute, relabel property types or remove rows."""
import numpy as np
import pandas as pd

NUMERIC_EDA=['price','area','front_width','front_road_width','n_bedrooms','n_bathrooms','n_floors']
CATEGORICAL_EDA=['city_province','district','property_type','legal','interior']
EDA_COLUMNS=NUMERIC_EDA+CATEGORICAL_EDA+['address','latitude','longitude','posted_date']


def missing_mask(frame,columns=None):
    columns=columns or [c for c in EDA_COLUMNS if c in frame]
    result=frame[columns].isna().copy()
    for c in columns:
        if pd.api.types.is_string_dtype(frame[c]) or frame[c].dtype==object:
            text=frame[c].astype('string').str.strip().str.lower()
            result[c]=result[c] | text.isin(['','chưa rõ','unknown','nan','none','null'])
    return result


def missing_summary(frame):
    mask=missing_mask(frame)
    return pd.DataFrame({'rows':len(frame),'missing_or_unknown':mask.sum(),
                         'missing_or_unknown_pct':mask.mean()*100}).sort_values('missing_or_unknown_pct',ascending=False)


def missing_by(frame,group):
    mask=missing_mask(frame)
    mask[group]=frame[group].fillna('Chưa rõ')
    return mask.groupby(group,dropna=False).mean().mul(100)


def price_summary(frame,groups,min_count=1):
    q=frame.loc[frame.price.notna() & frame.price.gt(0) & frame.area.gt(0)].copy()
    q['price_per_m2_million']=q.price*1000/q.area
    result=q.groupby(groups,dropna=False).agg(
        n_priced=('price','size'),median_price_billion=('price','median'),
        mean_price_billion=('price','mean'),q25_price=('price',lambda x:x.quantile(.25)),
        q75_price=('price',lambda x:x.quantile(.75)),median_area_m2=('area','median'),
        median_price_per_m2_million=('price_per_m2_million','median')).reset_index()
    return result[result.n_priced.ge(min_count)]


def train_outlier_flags(train,multiplier=3.):
    """Descriptive fence from train only. A flag is not a data-error verdict."""
    flags=pd.Series(False,index=train.index)
    bounds=[]
    for label,g in train.groupby('property_type'):
        if len(g)<30:
            continue
        values=pd.DataFrame({'log_price':np.log1p(g.price),'log_area':np.log1p(g.area),
                             'log_unit_price':np.log1p(g.price*1000/g.area)},index=g.index)
        q1,q3=values.quantile(.25),values.quantile(.75)
        iqr=q3-q1
        low,high=q1-multiplier*iqr,q3+multiplier*iqr
        flags.loc[g.index]=((values.lt(low)|values.gt(high)) & iqr.gt(0)).any(axis=1)
        bounds.extend({'property_type':label,'feature':c,'lower_log1p':low[c],
                       'upper_log1p':high[c],'n_train':len(g)} for c in values)
    return flags,pd.DataFrame(bounds)
