"""Shared input contract, leak-free GroupKFold geospatial/domain feature engineering, and ML pipeline."""
import re
import unicodedata
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NUMERIC = ['area', 'front_width', 'n_bedrooms', 'n_bathrooms', 'n_floors']
CATEGORICAL = ['city_province', 'district', 'property_type', 'legal', 'interior']
FEATURES = NUMERIC + CATEGORICAL

EXTENDED_OPTIONAL_COLUMNS = [
    'front_road_width',
    'latitude',
    'longitude',
    'address',
    'title',
    'source',
    'raw__facing_direction',
    'raw__balcony_direction',
    'raw__dimension_2',
]

VIETNAM_LAT_BOUNDS = (8.0, 24.0)
VIETNAM_LON_BOUNDS = (102.0, 110.0)

CITY_CBD_COORDS = {
    'Hồ Chí Minh': (10.7769, 106.7009),
    'Hà Nội': (21.0285, 105.8542),
    'Đà Nẵng': (16.0544, 108.2022),
    'Hải Phòng': (20.8449, 106.6881),
    'Cần Thơ': (10.0452, 105.7469),
    'Khánh Hòa': (12.2388, 109.1967),
    'Bình Dương': (10.9804, 106.6519),
    'Đồng Nai': (10.9574, 106.8427),
    'Lâm Đồng': (11.9404, 108.4583),
    'Bà Rịa - Vũng Tàu': (10.3460, 107.0843),
    'Quảng Ninh': (20.9599, 107.0425),
    'Thừa Thiên Huế': (16.4637, 107.5909),
    'Hưng Yên': (20.9467, 105.9482),
    'Bắc Ninh': (21.1861, 106.0763),
    'Long An': (10.5359, 106.4137),
}

THU_DUC_ALIASES = {
    'thu duc - quan 2': '2',
    'thu duc - quan 9': '9',
    'thu duc - quan thu duc': 'Thủ Đức',
}


def _norm_text(value):
    if pd.isna(value):
        return ''
    text = unicodedata.normalize('NFD', str(value).lower().replace('đ', 'd'))
    return ''.join(c for c in text if unicodedata.category(c) != 'Mn').strip()


def canonicalize_district(city_val, dist_val):
    city_str = 'Unknown' if pd.isna(city_val) else str(city_val).strip()
    dist_str = 'Unknown' if pd.isna(dist_val) else str(dist_val).strip()
    if city_str == 'Hồ Chí Minh':
        norm_d = _norm_text(dist_str)
        if norm_d in THU_DUC_ALIASES:
            dist_str = THU_DUC_ALIASES[norm_d]
    return f'{city_str} | {dist_str}'


def _extract_ward(address):
    if pd.isna(address):
        return 'unknown'
    m = re.search(r'(?:phường|p\.|xã|thị trấn)\s*([^,]+)', str(address), flags=re.IGNORECASE)
    if m:
        cleaned = re.sub(r'\s+', ' ', _norm_text(m.group(1))).strip()
        return cleaned[:32] if cleaned else 'unknown'
    return 'unknown'


def _extract_street(address):
    if pd.isna(address):
        return 'unknown'
    m = re.search(r'(?:đường|phố|quốc lộ|đại lộ|tỉnh lộ)\s+([^,]+)', str(address), flags=re.IGNORECASE)
    if m:
        cleaned = re.sub(r'\s+', ' ', _norm_text(m.group(1))).strip()
        return cleaned[:32] if cleaned else 'unknown'
    return 'unknown'


def _haversine_km(lat1, lon1, lat2, lon2):
    earth_r = 6371.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * earth_r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _broad_property_group(ptype):
    s = _norm_text(ptype)
    if 'chung cu' in s:
        return 'apartment'
    if 'biet thu' in s:
        return 'villa'
    if 'mat pho' in s or 'mat tien' in s:
        return 'streetfront'
    return 'house'


def _resolve_groups(X, groups):
    """Resolve grouping vector for GroupKFold; never used as a model feature."""
    if groups is not None:
        arr = np.asarray(groups, dtype=object)
        if len(arr) != len(X):
            raise ValueError('Length of groups must match number of rows in X')
        return pd.Series(arr).fillna('__missing_group__').astype(str).to_numpy()
    if isinstance(X, pd.DataFrame) and 'candidate_group_id' in X.columns:
        fallback = pd.Series([f'__row_{i}' for i in range(len(X))], index=X.index)
        return X['candidate_group_id'].fillna(fallback).astype(str).to_numpy()
    return None


def _make_cv_splits(n_samples, groups, n_splits, random_state=42):
    """Build GroupKFold splits when groups are supplied; otherwise KFold."""
    if groups is not None:
        n_unique = len(pd.unique(groups))
        actual_splits = min(n_splits, max(2, n_unique))
        if n_unique >= 2:
            gkf = GroupKFold(n_splits=actual_splits)
            return list(gkf.split(np.zeros(n_samples), groups=groups))
    actual_splits = min(n_splits, max(2, n_samples // 10))
    kf = KFold(n_splits=actual_splits, shuffle=True, random_state=random_state)
    return list(kf.split(np.zeros(n_samples)))


def prepare_inputs(frame):
    """Validate and standardize core model features (backward-compatible contract)."""
    missing = set(FEATURES) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing input columns: {sorted(missing)}')
    x = frame[FEATURES].copy()
    for col in NUMERIC:
        x[col] = pd.to_numeric(x[col], errors='raise').astype(float)
        if np.isinf(x[col]).any() or x[col].dropna().lt(0).any():
            raise ValueError(f'Invalid numeric input: {col}')
    if x.area.isna().any() or x.area.le(0).any():
        raise ValueError('Area must be positive and present')
    for col in CATEGORICAL:
        x[col] = x[col].astype(object).where(x[col].notna(), np.nan)
    x['district'] = [
        canonicalize_district(c, d)
        for c, d in zip(x['city_province'], x['district'])
    ]
    return x


def make_model(estimator, scale=False):
    """Baseline scikit-learn pipeline (kept for regression tests and Ridge/RF baselines)."""
    numeric = [('impute', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True))]
    if scale:
        numeric.append(('scale', StandardScaler()))
    pre = ColumnTransformer([
        ('numeric', Pipeline(numeric), NUMERIC),
        ('categorical', Pipeline([
            ('impute', SimpleImputer(strategy='constant', fill_value='Unknown')),
            ('encode', OneHotEncoder(handle_unknown='ignore'))]), CATEGORICAL)])
    pipeline = Pipeline([('input', FunctionTransformer(prepare_inputs)),
                         ('preprocess', pre), ('model', estimator)])
    return TransformedTargetRegressor(regressor=pipeline, func=np.log1p, inverse_func=np.expm1)


class RealEstateFeatureEngineer(BaseEstimator, TransformerMixin):
    """Leak-free domain, geospatial, hierarchical-imputation, and GroupKFold OOF feature engineer.

    All label-dependent features (Spatial KNN price/m2 surfaces and m-estimate Target Encodings)
    and coordinate centroids are computed strictly OUT-OF-FOLD via GroupKFold during fit_transform(),
    guaranteeing ZERO self-label leakage (even on tied coordinates) and ZERO group leakage.
    candidate_group_id is strictly excluded from output features.
    """

    def __init__(self, n_oof_splits=5, te_smooth=10.0, knn_k_list=(5, 15, 30), random_state=42):
        self.n_oof_splits = n_oof_splits
        self.te_smooth = te_smooth
        self.knn_k_list = knn_k_list
        self.random_state = random_state

    def _validate_and_extract_base(self, df):
        if not isinstance(df, pd.DataFrame):
            raise TypeError('RealEstateFeatureEngineer expects a pandas DataFrame')
        missing = set(FEATURES) - set(df.columns)
        if missing:
            raise ValueError(f'Missing required columns: {sorted(missing)}')

        out = pd.DataFrame(index=df.index)
        for col in NUMERIC:
            vals = pd.to_numeric(df[col], errors='coerce').astype(float)
            if np.isinf(vals).any() or vals.dropna().lt(0).any():
                raise ValueError(f'Invalid numeric input: {col}')
            out[col] = vals
        if out['area'].isna().any() or out['area'].le(0).any():
            raise ValueError('Area must be positive and present')

        # Optional numeric columns
        for col in ['front_road_width', 'raw__dimension_2']:
            if col in df.columns:
                vals = pd.to_numeric(df[col], errors='coerce').astype(float)
                vals = vals.where(np.isfinite(vals) & vals.gt(0))
                out[col] = vals
            else:
                out[col] = np.nan

        # Coordinates with Vietnam bounding-box validation
        if 'latitude' in df.columns and 'longitude' in df.columns:
            lat = pd.to_numeric(df['latitude'], errors='coerce').astype(float)
            lon = pd.to_numeric(df['longitude'], errors='coerce').astype(float)
            valid = lat.between(*VIETNAM_LAT_BOUNDS) & lon.between(*VIETNAM_LON_BOUNDS)
            out['latitude'] = lat.where(valid)
            out['longitude'] = lon.where(valid)
        else:
            out['latitude'] = np.nan
            out['longitude'] = np.nan

        for col in CATEGORICAL:
            out[col] = df[col].fillna('Unknown').astype(str).str.strip()
            out.loc[out[col].eq(''), col] = 'Unknown'

        out['source'] = (
            df['source'].fillna('Unknown').astype(str).str.strip()
            if 'source' in df.columns else 'Unknown'
        )
        out['facing'] = (
            df['raw__facing_direction'].fillna('Unknown').astype(str).str.strip()
            if 'raw__facing_direction' in df.columns else 'Unknown'
        )
        addr_series = df['address'] if 'address' in df.columns else pd.Series(np.nan, index=df.index)
        title_series = df['title'] if 'title' in df.columns else pd.Series(np.nan, index=df.index)

        # Canonical location keys
        out['district_full'] = [
            canonicalize_district(c, d) for c, d in zip(out['city_province'], out['district'])
        ]
        ward_raw = addr_series.map(_extract_ward)
        street_raw = addr_series.map(_extract_street)
        out['ward_full'] = out['district_full'] + ' | ' + ward_raw
        out['street_full'] = out['district_full'] + ' | ' + street_raw
        out['broad_type'] = out['property_type'].map(_broad_property_group)
        out['city_type'] = out['city_province'] + ' | ' + out['property_type']
        out['dist_type'] = out['district_full'] + ' | ' + out['property_type']
        out['ward_type'] = out['ward_full'] + ' | ' + out['property_type']
        out['dist_broad_type'] = out['district_full'] + ' | ' + out['broad_type']

        # Structural & geometric ratios
        area = out['area']
        fw = out['front_width'].where(out['front_width'].gt(0))
        frw = out['front_road_width'].where(out['front_road_width'].gt(0))
        floors = out['n_floors'].where(out['n_floors'].gt(0))
        beds = out['n_bedrooms'].where(out['n_bedrooms'].gt(0))
        baths = out['n_bathrooms'].where(out['n_bathrooms'].gt(0))

        out['log_area'] = np.log1p(area)
        out['sqrt_area'] = np.sqrt(area)
        out['log_front_width'] = np.log1p(fw)
        out['log_front_road_width'] = np.log1p(frw)
        out['total_floor_area'] = area * floors.fillna(1.0)
        out['log_total_floor_area'] = np.log1p(out['total_floor_area'])
        out['area_per_floor'] = area / floors
        est_depth = out['raw__dimension_2'].fillna(area / fw).clip(lower=1.0, upper=200.0)
        out['est_depth'] = est_depth
        out['aspect_ratio'] = (fw / est_depth).clip(lower=0.02, upper=10.0)
        out['rooms_total'] = out['n_bedrooms'].fillna(0.0) + out['n_bathrooms'].fillna(0.0)
        out['bath_bed_ratio'] = (baths / (beds + 1.0)).clip(lower=0.0, upper=5.0)
        out['area_per_bed'] = (area / beds).clip(lower=1.0, upper=500.0)

        # Missingness & provenance indicators
        out['has_coords'] = (out['latitude'].notna() & out['longitude'].notna()).astype(float)
        out['has_front_width'] = fw.notna().astype(float)
        out['has_front_road'] = frw.notna().astype(float)
        out['has_floors'] = floors.notna().astype(float)
        out['is_muaban'] = (out['source'].str.lower() == 'muaban').astype(float)
        out['is_apartment'] = (out['broad_type'] == 'apartment').astype(float)
        out['is_streetfront'] = (out['broad_type'] == 'streetfront').astype(float)
        out['is_villa'] = (out['broad_type'] == 'villa').astype(float)

        # Non-price physical text signals (gracefully 0 when title/address absent)
        combined_text = (
            title_series.fillna('').astype(str) + ' ' + addr_series.fillna('').astype(str)
        ).map(_norm_text)
        out['has_title'] = title_series.notna().astype(float)
        out['kw_mat_tien'] = combined_text.str.contains(r'mat tien|mat pho|mat duong', regex=True).astype(float)
        out['kw_hem'] = combined_text.str.contains(r'\bhem\b|\bngo\b|\bkiet\b', regex=True).astype(float)
        out['kw_o_to'] = combined_text.str.contains(r'o to|\boto\b|xe hoi|gara|xe tai', regex=True).astype(float)
        out['kw_thang_may'] = combined_text.str.contains(r'thang may', regex=True).astype(float)
        out['kw_goc'] = combined_text.str.contains(r'lo goc|can goc|2 mat|3 mat|\b2mt\b|\b3mt\b', regex=True).astype(float)
        out['kw_du_an'] = combined_text.str.contains(
            r'du an|vinhomes|masteri|ciputra|ecopark|aqua city|global city|\bsala\b|phu my hung|splendora|mailand|van phuc|lavida',
            regex=True,
        ).astype(float)
        out['kw_dong_tien'] = combined_text.str.contains(
            r'dong tien|cho thue|can ho dich vu|\bchdv\b|khach san|toa nha|building',
            regex=True,
        ).astype(float)
        out['kw_cao_cap'] = combined_text.str.contains(
            r'full noi that|cao cap|\bvip\b|view bien|view song|view ho|penthouse|duplex',
            regex=True,
        ).astype(float)
        out['kw_no_hau'] = combined_text.str.contains(r'no hau|vuong vuc|vuong dep', regex=True).astype(float)
        return out

    @staticmethod
    def _fit_centroids(df_slice):
        valid = df_slice.loc[df_slice['latitude'].notna() & df_slice['longitude'].notna()]
        ward_counts = valid.groupby('ward_full').size()
        good_wards = ward_counts[ward_counts >= 3].index
        return {
            'cbd_coords': dict(CITY_CBD_COORDS),
            'ward_lat': valid[valid['ward_full'].isin(good_wards)].groupby('ward_full')['latitude'].median().to_dict(),
            'ward_lon': valid[valid['ward_full'].isin(good_wards)].groupby('ward_full')['longitude'].median().to_dict(),
            'dist_lat': valid.groupby('district_full')['latitude'].median().to_dict(),
            'dist_lon': valid.groupby('district_full')['longitude'].median().to_dict(),
            'city_lat': valid.groupby('city_province')['latitude'].median().to_dict(),
            'city_lon': valid.groupby('city_province')['longitude'].median().to_dict(),
            'glob_lat': float(valid['latitude'].median()) if len(valid) else 10.8231,
            'glob_lon': float(valid['longitude'].median()) if len(valid) else 106.6297,
        }

    @staticmethod
    def _apply_centroids(df_slice, centroids):
        # Persist the feature configuration with the fitted state, not globals
        # that can change after a model is serialized.
        cbd_coords = centroids.get('cbd_coords', CITY_CBD_COORDS)
        lat = (
            df_slice['latitude']
            .fillna(df_slice['ward_full'].map(centroids['ward_lat']))
            .fillna(df_slice['district_full'].map(centroids['dist_lat']))
            .fillna(df_slice['city_province'].map(centroids['city_lat']))
            .fillna(centroids['glob_lat'])
        )
        lon = (
            df_slice['longitude']
            .fillna(df_slice['ward_full'].map(centroids['ward_lon']))
            .fillna(df_slice['district_full'].map(centroids['dist_lon']))
            .fillna(df_slice['city_province'].map(centroids['city_lon']))
            .fillna(centroids['glob_lon'])
        )
        cos30, sin30 = np.cos(np.pi / 6.0), np.sin(np.pi / 6.0)
        cos60, sin60 = np.cos(np.pi / 3.0), np.sin(np.pi / 3.0)

        cbd_lat = df_slice['city_province'].map(
            lambda c: cbd_coords[c][0] if c in cbd_coords else np.nan
        ).fillna(df_slice['city_province'].map(centroids['city_lat'])).fillna(centroids['glob_lat'])
        cbd_lon = df_slice['city_province'].map(
            lambda c: cbd_coords[c][1] if c in cbd_coords else np.nan
        ).fillna(df_slice['city_province'].map(centroids['city_lon'])).fillna(centroids['glob_lon'])

        dist_cbd = np.clip(
            _haversine_km(lat.to_numpy(), lon.to_numpy(), cbd_lat.to_numpy(), cbd_lon.to_numpy()),
            0.0,
            200.0,
        )
        spatial_cols = pd.DataFrame({
            'lat_clean': lat.to_numpy(),
            'lon_clean': lon.to_numpy(),
            'rot30_lat': (lat * cos30 + lon * sin30).to_numpy(),
            'rot30_lon': (-lat * sin30 + lon * cos30).to_numpy(),
            'rot60_lat': (lat * cos60 + lon * sin60).to_numpy(),
            'rot60_lon': (-lat * sin60 + lon * cos60).to_numpy(),
            'dist_to_cbd_km': dist_cbd,
            'log_dist_cbd': np.log1p(dist_cbd),
        }, index=df_slice.index)
        return spatial_cols

    def _fit_knn_index(self, spatial_tr, broad_type_tr, y_tr):
        coords_rad = np.radians(spatial_tr[['lat_clean', 'lon_clean']].to_numpy())
        max_k = min(max(self.knn_k_list), len(y_tr))
        nn_global = NearestNeighbors(n_neighbors=max_k, metric='haversine', n_jobs=-1)
        nn_global.fit(coords_rad)

        nn_by_type = {}
        for btype in pd.unique(broad_type_tr):
            mask = (broad_type_tr == btype).to_numpy()
            if mask.sum() >= 3:
                k_sub = min(7, int(mask.sum()))
                nn_sub = NearestNeighbors(n_neighbors=k_sub, metric='haversine', n_jobs=-1)
                nn_sub.fit(coords_rad[mask])
                nn_by_type[btype] = (nn_sub, y_tr[mask])

        return {
            'nn_global': nn_global,
            'nn_by_type': nn_by_type,
            'y_tr': y_tr.copy(),
            'global_mean': float(np.mean(y_tr)),
        }

    def _query_knn_index(self, spatial_q, broad_type_q, knn_state):
        """Query a strictly disjoint training KNN index (zero self/group leakage)."""
        coords_rad = np.radians(spatial_q[['lat_clean', 'lon_clean']].to_numpy())
        y_tr = knn_state['y_tr']
        g_mean = knn_state['global_mean']
        max_k = min(max(self.knn_k_list), len(y_tr))
        dists, indices = knn_state['nn_global'].kneighbors(coords_rad, n_neighbors=max_k)

        out_cols = {}
        for k in self.knn_k_list:
            k_eff = min(k, max_k)
            nb_idx = indices[:, :k_eff]
            nb_d_km = dists[:, :k_eff] * 6371.0
            nb_y = y_tr[nb_idx]
            w = 1.0 / (nb_d_km + 0.15)
            out_cols[f'knn{k}_med_y'] = np.median(nb_y, axis=1)
            out_cols[f'knn{k}_wmean_y'] = np.sum(nb_y * w, axis=1) / np.sum(w, axis=1)
            if k == 5:
                out_cols['knn5_mean_dist_km'] = np.log1p(np.mean(nb_d_km, axis=1))
                out_cols['knn5_std_y'] = np.std(nb_y, axis=1)

        same_wmean = np.full(len(spatial_q), g_mean, dtype=float)
        same_med = np.full(len(spatial_q), g_mean, dtype=float)
        for btype, (nn_sub, y_sub) in knn_state['nn_by_type'].items():
            mask = (broad_type_q == btype).to_numpy()
            if not mask.any():
                continue
            k_sub = min(7, len(y_sub))
            d_sub, idx_sub = nn_sub.kneighbors(coords_rad[mask], n_neighbors=k_sub)
            nb_d_km = d_sub * 6371.0
            nb_y = y_sub[idx_sub]
            w = 1.0 / (nb_d_km + 0.15)
            same_wmean[mask] = np.sum(nb_y * w, axis=1) / np.sum(w, axis=1)
            same_med[mask] = np.median(nb_y, axis=1)
        out_cols['knn_sametype_wmean_y'] = same_wmean
        out_cols['knn_sametype_med_y'] = same_med
        return pd.DataFrame(out_cols, index=spatial_q.index)

    def _fit_target_stats(self, df_cat, y_unit):
        stats = {}
        global_mean = float(np.mean(y_unit))
        global_med = float(np.median(y_unit))
        for col in self.te_cols_:
            grp = pd.DataFrame({'k': df_cat[col].values, 'y': y_unit}).groupby('k')['y']
            cnt = grp.count()
            mean = grp.mean()
            med = grp.median()
            std = grp.std().fillna(0.0)
            smooth = self.te_smooth
            stats[col] = {
                'mean': ((cnt * mean + smooth * global_mean) / (cnt + smooth)).to_dict(),
                'med': ((cnt * med + smooth * global_med) / (cnt + smooth)).to_dict(),
                'std': std.to_dict(),
                'log_cnt': np.log1p(cnt).to_dict(),
            }
        return stats, global_mean, global_med

    def _apply_target_stats(self, df_cat, stats, global_mean, global_med):
        new_cols = {}
        for col in self.te_cols_:
            col_stats = stats[col]
            new_cols[f'te_mean__{col}'] = df_cat[col].map(col_stats['mean']).fillna(global_mean).to_numpy()
            new_cols[f'te_med__{col}'] = df_cat[col].map(col_stats['med']).fillna(global_med).to_numpy()
            if col in ('district_full', 'ward_full', 'dist_type'):
                new_cols[f'te_logcnt__{col}'] = df_cat[col].map(col_stats['log_cnt']).fillna(0.0).to_numpy()
                new_cols[f'te_std__{col}'] = df_cat[col].map(col_stats['std']).fillna(0.0).to_numpy()
        return pd.DataFrame(new_cols, index=df_cat.index)

    def fit(self, X, y=None, groups=None):
        self._fit_internal(X, y, groups=groups, return_transformed=False)
        return self

    def fit_transform(self, X, y=None, groups=None):
        return self._fit_internal(X, y, groups=groups, return_transformed=True)

    def _fit_internal(self, X, y, groups=None, return_transformed=False):
        if y is None:
            raise ValueError('RealEstateFeatureEngineer requires target y during fit')
        base = self._validate_and_extract_base(X)
        y_arr = np.asarray(y, dtype=float)
        group_arr = _resolve_groups(X, groups)

        self.te_cols_ = [
            'city_province', 'district_full', 'ward_full', 'street_full',
            'property_type', 'city_type', 'dist_type', 'ward_type',
            'dist_broad_type', 'legal', 'interior', 'facing', 'source',
        ]
        self.base_numeric_cols_ = [
            'area', 'log_area', 'sqrt_area',
            'front_width', 'log_front_width',
            'front_road_width', 'log_front_road_width',
            'n_bedrooms', 'n_bathrooms', 'n_floors',
            'total_floor_area', 'log_total_floor_area',
            'area_per_floor', 'est_depth', 'aspect_ratio',
            'rooms_total', 'bath_bed_ratio', 'area_per_bed',
            'has_coords', 'has_front_width', 'has_front_road', 'has_floors',
            'is_muaban', 'is_apartment', 'is_streetfront', 'is_villa',
            'has_title', 'kw_mat_tien', 'kw_hem', 'kw_o_to', 'kw_thang_may',
            'kw_goc', 'kw_du_an', 'kw_dong_tien', 'kw_cao_cap', 'kw_no_hau',
        ]
        self.spatial_cols_ = [
            'lat_clean', 'lon_clean',
            'rot30_lat', 'rot30_lon', 'rot60_lat', 'rot60_lon',
            'dist_to_cbd_km', 'log_dist_cbd',
        ]
        self.knn_cols_ = [
            'knn5_med_y', 'knn5_wmean_y', 'knn5_mean_dist_km', 'knn5_std_y',
            'knn15_med_y', 'knn15_wmean_y',
            'knn30_med_y', 'knn30_wmean_y',
            'knn_sametype_wmean_y', 'knn_sametype_med_y',
        ]
        self.te_generated_cols_ = []
        for col in self.te_cols_:
            self.te_generated_cols_.append(f'te_mean__{col}')
            self.te_generated_cols_.append(f'te_med__{col}')
            if col in ('district_full', 'ward_full', 'dist_type'):
                self.te_generated_cols_.append(f'te_logcnt__{col}')
                self.te_generated_cols_.append(f'te_std__{col}')
        self.output_columns_ = (
            self.base_numeric_cols_ + self.spatial_cols_ + self.knn_cols_ + self.te_generated_cols_
        )

        # 1. Fit full-train learned state strictly for transform() on unseen validation/test rows
        self.full_centroids_ = self._fit_centroids(base)
        full_spatial = self._apply_centroids(base, self.full_centroids_)
        self.full_knn_state_ = self._fit_knn_index(full_spatial, base['broad_type'], y_arr)
        self.full_te_stats_, self.global_mean_y_, self.global_med_y_ = self._fit_target_stats(base, y_arr)

        if not return_transformed:
            return self

        # 2. Strictly GroupKFold Out-of-Fold computation for BOTH Spatial KNN and Target Encoding!
        # Guarantees 0% self-label leakage (even on tied coordinates) and 0% group leakage.
        splits = _make_cv_splits(len(base), group_arr, self.n_oof_splits, self.random_state)
        oof_spatial = pd.DataFrame(np.nan, index=base.index, columns=self.spatial_cols_, dtype=float)
        oof_knn = pd.DataFrame(np.nan, index=base.index, columns=self.knn_cols_, dtype=float)
        oof_te = pd.DataFrame(np.nan, index=base.index, columns=self.te_generated_cols_, dtype=float)

        for tr_idx, va_idx in splits:
            if group_arr is not None:
                assert set(group_arr[tr_idx]).isdisjoint(set(group_arr[va_idx]))
            tr_slice = base.iloc[tr_idx]
            va_slice = base.iloc[va_idx]
            y_tr = y_arr[tr_idx]

            # Fold-only centroids
            fold_centroids = self._fit_centroids(tr_slice)
            sp_tr = self._apply_centroids(tr_slice, fold_centroids)
            sp_va = self._apply_centroids(va_slice, fold_centroids)
            oof_spatial.iloc[va_idx] = sp_va[self.spatial_cols_].to_numpy()

            # Fold-only disjoint Spatial KNN
            fold_knn_state = self._fit_knn_index(sp_tr, tr_slice['broad_type'], y_tr)
            knn_va = self._query_knn_index(sp_va, va_slice['broad_type'], fold_knn_state)
            oof_knn.iloc[va_idx] = knn_va[self.knn_cols_].to_numpy()

            # Fold-only Target Encoding
            fold_te_stats, g_mean, g_med = self._fit_target_stats(tr_slice, y_tr)
            te_va = self._apply_target_stats(va_slice, fold_te_stats, g_mean, g_med)
            oof_te.iloc[va_idx] = te_va[self.te_generated_cols_].to_numpy()

        out_df = pd.concat([base[self.base_numeric_cols_], oof_spatial, oof_knn, oof_te], axis=1)
        return out_df[self.output_columns_].astype(float)

    def transform(self, X):
        base = self._validate_and_extract_base(X)
        spatial = self._apply_centroids(base, self.full_centroids_)
        knn = self._query_knn_index(spatial, base['broad_type'], self.full_knn_state_)
        te = self._apply_target_stats(base, self.full_te_stats_, self.global_mean_y_, self.global_med_y_)
        out_df = pd.concat([base[self.base_numeric_cols_], spatial, knn, te], axis=1)
        return out_df[self.output_columns_].astype(float)


COMPONENT_LABELS = {
    'catboost_rmse': 'CatBoost RMSE (engineered features)',
    'catboost_mae': 'CatBoost MAE (engineered features)',
    'lgbm_l2': 'LightGBM L2 (engineered features)',
    'lgbm_l1': 'LightGBM L1 (engineered features)',
    'xgb_l2': 'XGBoost L2 (engineered features)',
    'xgb_l1': 'XGBoost L1 (engineered features)',
    'extratrees': 'ExtraTrees (engineered features)',
}


class FittedComponentRegressor(BaseEstimator, RegressorMixin):
    """Serve a fitted component with exactly the ensemble's fitted feature state.

    Model selection happens on development folds; this wrapper does not refit or
    select using test labels. Keep the other components for comparison.
    """

    def __init__(self, ensemble, component):
        self.ensemble = ensemble
        self.component = component

    def predict(self, X):
        return self.ensemble.predict_component(X, self.component)


class SmartRealEstateEnsemble(BaseEstimator, RegressorMixin):
    """Diverse multi-family ensemble on log(price/area) with GroupKFold OOF weight optimization."""

    def __init__(self, models=None, n_oof_splits=5, random_state=42, use_sample_weights=True):
        self.models = models
        self.n_oof_splits = n_oof_splits
        self.random_state = random_state
        self.use_sample_weights = use_sample_weights

    def _build_default_models(self):
        from catboost import CatBoostRegressor
        from lightgbm import LGBMRegressor
        from xgboost import XGBRegressor

        return [
            ('catboost_rmse', CatBoostRegressor(
                loss_function='RMSE', iterations=850, learning_rate=0.045, depth=6,
                l2_leaf_reg=5.0, random_strength=1.0, subsample=0.8,
                random_seed=self.random_state, verbose=0, thread_count=-1,
                allow_writing_files=False,
            )),
            ('catboost_mae', CatBoostRegressor(
                loss_function='MAE', iterations=850, learning_rate=0.05, depth=6,
                l2_leaf_reg=5.0, random_strength=1.0, subsample=0.8,
                random_seed=self.random_state + 1, verbose=0, thread_count=-1,
                allow_writing_files=False,
            )),
            ('lgbm_l2', LGBMRegressor(
                objective='regression', n_estimators=800, learning_rate=0.03,
                num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.75, reg_alpha=0.5, reg_lambda=5.0,
                random_state=self.random_state, n_jobs=-1, verbosity=-1,
            )),
            ('lgbm_l1', LGBMRegressor(
                objective='regression_l1', n_estimators=800, learning_rate=0.03,
                num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.75, reg_alpha=0.5, reg_lambda=5.0,
                random_state=self.random_state + 2, n_jobs=-1, verbosity=-1,
            )),
            ('xgb_l2', XGBRegressor(
                objective='reg:squarederror', n_estimators=800, learning_rate=0.03,
                max_depth=5, min_child_weight=5, subsample=0.8, colsample_bytree=0.75,
                reg_alpha=0.5, reg_lambda=5.0, tree_method='hist',
                random_state=self.random_state, n_jobs=-1, verbosity=0,
            )),
            ('xgb_l1', XGBRegressor(
                objective='reg:absoluteerror', n_estimators=800, learning_rate=0.035,
                max_depth=5, min_child_weight=5, subsample=0.8, colsample_bytree=0.75,
                reg_alpha=0.5, reg_lambda=5.0, tree_method='hist',
                random_state=self.random_state + 3, n_jobs=-1, verbosity=0,
            )),
            ('extratrees', ExtraTreesRegressor(
                n_estimators=150, max_depth=22, min_samples_leaf=3, max_features=0.7,
                random_state=self.random_state, n_jobs=-1,
            )),
        ]

    @staticmethod
    def _needs_imputation(model_name):
        return model_name in ('extratrees', 'random_forest', 'ridge')

    def _compute_robust_weights(self, z_train):
        """Downweight obvious corrupted unit-error training outliers (< 5M VND/m2)."""
        ppm2 = np.exp(z_train) * 1000.0
        w = np.ones(len(z_train), dtype=float)
        if self.use_sample_weights:
            w[ppm2 < 5.0] = 0.15
            w[(ppm2 >= 5.0) & (ppm2 < 10.0)] = 0.50
            w[ppm2 > 1500.0] = 0.50
        return w

    def fit(self, X, y, groups=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError('SmartRealEstateEnsemble expects a pandas DataFrame')
        y_price = np.asarray(y, dtype=float)
        area = pd.to_numeric(X['area'], errors='raise').to_numpy(dtype=float)
        if not (np.isfinite(y_price).all() and (y_price > 0).all()):
            raise ValueError('Target prices must be finite and positive')

        group_arr = _resolve_groups(X, groups)
        z_target = np.log(y_price / area)
        self.z_min_ = float(np.percentile(z_target, 0.2)) - 0.8
        self.z_max_ = float(np.percentile(z_target, 99.8)) + 0.8

        model_specs = self.models if self.models is not None else self._build_default_models()
        self.model_names_ = [name for name, _ in model_specs]

        # 1. Strictly GroupKFold OOF for base predictions & non-negative weight optimization
        splits = _make_cv_splits(len(X), group_arr, self.n_oof_splits, self.random_state)
        oof_preds_z = np.zeros((len(X), len(model_specs)), dtype=float)

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for tr_idx, va_idx in splits:
                if group_arr is not None:
                    assert set(group_arr[tr_idx]).isdisjoint(set(group_arr[va_idx]))
                X_tr_df, X_va_df = X.iloc[tr_idx], X.iloc[va_idx]
                z_tr = z_target[tr_idx]
                g_tr = group_arr[tr_idx] if group_arr is not None else None
                sw_tr = self._compute_robust_weights(z_tr)

                fe = RealEstateFeatureEngineer(random_state=self.random_state)
                X_tr_mat = fe.fit_transform(X_tr_df, z_tr, groups=g_tr).to_numpy(dtype=float)
                X_va_mat = fe.transform(X_va_df).to_numpy(dtype=float)

                imp = SimpleImputer(strategy='median', keep_empty_features=True)
                X_tr_imp = imp.fit_transform(X_tr_mat)
                X_va_imp = imp.transform(X_va_mat)

                for m_idx, (m_name, est) in enumerate(model_specs):
                    m = clone(est)
                    if self._needs_imputation(m_name):
                        m.fit(X_tr_imp, z_tr, sample_weight=sw_tr)
                        oof_preds_z[va_idx, m_idx] = m.predict(X_va_imp)
                    else:
                        m.fit(X_tr_mat, z_tr, sample_weight=sw_tr)
                        oof_preds_z[va_idx, m_idx] = m.predict(X_va_mat)

        # Optimize non-negative blend weights for original-scale price MAE
        def loss_fn(raw_weights):
            w = raw_weights / np.sum(raw_weights)
            pred_z = np.clip(oof_preds_z @ w, self.z_min_, self.z_max_)
            pred_price = np.exp(pred_z) * area
            return mean_absolute_error(y_price, pred_price)

        init_w = np.ones(len(model_specs)) / len(model_specs)
        bounds = [(0.0, 1.0)] * len(model_specs)
        constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}
        opt = minimize(loss_fn, init_w, method='SLSQP', bounds=bounds, constraints=constraints)
        weights = np.clip(opt.x, 0.0, 1.0)
        weights = weights / np.sum(weights) if weights.sum() > 0 else init_w
        self.weights_ = dict(zip(self.model_names_, [float(round(w, 4)) for w in weights]))
        self.weight_vector_ = weights

        self.oof_mae_by_model_ = {}
        for m_idx, m_name in enumerate(self.model_names_):
            p_m = np.exp(np.clip(oof_preds_z[:, m_idx], self.z_min_, self.z_max_)) * area
            self.oof_mae_by_model_[m_name] = float(mean_absolute_error(y_price, p_m))
        p_ens = np.exp(np.clip(oof_preds_z @ weights, self.z_min_, self.z_max_)) * area
        self.oof_ensemble_mae_ = float(mean_absolute_error(y_price, p_ens))

        # 2. Fit final feature engineer & base models on full training fold using GroupKFold OOF
        self.fe_ = RealEstateFeatureEngineer(random_state=self.random_state)
        X_full_mat = self.fe_.fit_transform(X, z_target, groups=group_arr).to_numpy(dtype=float)
        self.imputer_ = SimpleImputer(strategy='median', keep_empty_features=True)
        X_full_imp = self.imputer_.fit_transform(X_full_mat)
        sw_full = self._compute_robust_weights(z_target)

        self.fitted_models_ = []
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for (m_name, est), w in zip(model_specs, weights):
                m = clone(est)
                if self._needs_imputation(m_name):
                    m.fit(X_full_imp, z_target, sample_weight=sw_full)
                else:
                    m.fit(X_full_mat, z_target, sample_weight=sw_full)
                self.fitted_models_.append((m_name, m, float(w)))

        return self

    def predict_components(self, X):
        """Return per-model and blended predictions in original billion VND scale."""
        area = pd.to_numeric(X['area'], errors='raise').to_numpy(dtype=float)
        X_mat = self.fe_.transform(X).to_numpy(dtype=float)
        preds_z = {}
        blended_z = np.zeros(len(X), dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            X_imp = self.imputer_.transform(X_mat)
            for m_name, m, w in self.fitted_models_:
                if self._needs_imputation(m_name):
                    pz = m.predict(X_imp)
                else:
                    pz = m.predict(X_mat)
                pz = np.clip(pz, self.z_min_, self.z_max_)
                preds_z[m_name] = np.exp(pz) * area
                blended_z += w * pz
        preds_z['ensemble'] = np.exp(np.clip(blended_z, self.z_min_, self.z_max_)) * area
        return preds_z

    def predict_component(self, X, component):
        """Predict one frozen component without executing unrelated estimators."""
        candidates = {name: estimator for name, estimator, _ in self.fitted_models_}
        if component not in candidates:
            raise ValueError(f'Unknown fitted component: {component}')
        matrix = self.fe_.transform(X).to_numpy(dtype=float)
        if self._needs_imputation(component):
            matrix = self.imputer_.transform(matrix)
        unit_log = candidates[component].predict(matrix)
        area = pd.to_numeric(X['area'], errors='raise').to_numpy(dtype=float)
        return np.exp(np.clip(unit_log, self.z_min_, self.z_max_)) * area

    def predict(self, X):
        return self.predict_components(X)['ensemble']
