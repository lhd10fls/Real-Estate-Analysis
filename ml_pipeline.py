"""Shared input contract, leak-free geospatial/domain feature engineering, and ML pipeline."""
import re
import unicodedata
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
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
    # District names are meaningful only within their province/city.
    x['district'] = [
        canonicalize_district(c, d)
        for c, d in zip(x['city_province'], x['district'])
    ]
    return x


def make_model(estimator, scale=False):
    """Baseline scikit-learn pipeline (kept for regression tests and Ridge comparison)."""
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
    """Leak-free domain, geospatial, hierarchical-imputation, and OOF target-encoding transformer.

    All learned statistics (hierarchical coordinate centroids, spatial KNN price/m2 surfaces,
    and m-estimate smoothed target encodings) are fit STRICTLY on training data.
    During fit_transform(), leave-one-out spatial KNN and internal K-fold OOF target encoding
    prevent overfitting and target leakage.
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
            valid = (
                lat.between(*VIETNAM_LAT_BOUNDS)
                & lon.between(*VIETNAM_LON_BOUNDS)
            )
            out['latitude'] = lat.where(valid)
            out['longitude'] = lon.where(valid)
        else:
            out['latitude'] = np.nan
            out['longitude'] = np.nan

        # Core & optional categorical columns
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

        # Canonical keys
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

        # Physical & geometric features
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
        est_depth = out['raw__dimension_2'].fillna(area / fw)
        est_depth = est_depth.clip(lower=1.0, upper=200.0)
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

        # Vietnamese real estate text signals (gracefully 0 when title/address absent)
        combined_text = (title_series.fillna('').astype(str) + ' ' + addr_series.fillna('').astype(str)).map(_norm_text)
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

    def _apply_spatial_coordinates(self, base):
        # Hierarchical centroid imputation: ward (>=3) -> district -> city -> global
        lat = (
            base['latitude']
            .fillna(base['ward_full'].map(self.ward_lat_))
            .fillna(base['district_full'].map(self.dist_lat_))
            .fillna(base['city_province'].map(self.city_lat_))
            .fillna(self.glob_lat_)
        )
        lon = (
            base['longitude']
            .fillna(base['ward_full'].map(self.ward_lon_))
            .fillna(base['district_full'].map(self.dist_lon_))
            .fillna(base['city_province'].map(self.city_lon_))
            .fillna(self.glob_lon_)
        )
        base['lat_clean'] = lat
        base['lon_clean'] = lon

        # Rotated coordinates (30 and 60 degrees) for diagonal urban axes
        cos30, sin30 = np.cos(np.pi / 6.0), np.sin(np.pi / 6.0)
        cos60, sin60 = np.cos(np.pi / 3.0), np.sin(np.pi / 3.0)
        base['rot30_lat'] = lat * cos30 + lon * sin30
        base['rot30_lon'] = -lat * sin30 + lon * cos30
        base['rot60_lat'] = lat * cos60 + lon * sin60
        base['rot60_lon'] = -lat * sin60 + lon * cos60

        # Distance to own city CBD (fallback to learned city centroid)
        cbd_lat = base['city_province'].map(
            lambda c: CITY_CBD_COORDS[c][0] if c in CITY_CBD_COORDS else np.nan
        ).fillna(base['city_province'].map(self.city_lat_)).fillna(self.glob_lat_)
        cbd_lon = base['city_province'].map(
            lambda c: CITY_CBD_COORDS[c][1] if c in CITY_CBD_COORDS else np.nan
        ).fillna(base['city_province'].map(self.city_lon_)).fillna(self.glob_lon_)

        dist_cbd = _haversine_km(lat.to_numpy(), lon.to_numpy(), cbd_lat.to_numpy(), cbd_lon.to_numpy())
        base['dist_to_cbd_km'] = np.clip(dist_cbd, 0.0, 200.0)
        base['log_dist_cbd'] = np.log1p(base['dist_to_cbd_km'])
        return base

    def _compute_knn_features(self, base, is_train=False):
        coords_rad = np.radians(base[['lat_clean', 'lon_clean']].to_numpy())
        max_k = max(self.knn_k_list)
        n_query = min(max_k + (1 if is_train else 0), len(self.train_y_unit_))
        dists, indices = self.nn_global_.kneighbors(coords_rad, n_neighbors=n_query)

        start = 1 if is_train else 0
        for k in self.knn_k_list:
            end = min(start + k, n_query)
            if end <= start:
                base[f'knn{k}_med_y'] = self.global_mean_y_
                base[f'knn{k}_wmean_y'] = self.global_mean_y_
                continue
            nb_idx = indices[:, start:end]
            nb_d_km = dists[:, start:end] * 6371.0
            nb_y = self.train_y_unit_[nb_idx]
            w = 1.0 / (nb_d_km + 0.15)
            base[f'knn{k}_med_y'] = np.median(nb_y, axis=1)
            base[f'knn{k}_wmean_y'] = np.sum(nb_y * w, axis=1) / np.sum(w, axis=1)
            if k == 5:
                base['knn5_mean_dist_km'] = np.log1p(np.mean(nb_d_km, axis=1))
                base['knn5_std_y'] = np.std(nb_y, axis=1)

        # Same-broad-property-type KNN (k=7)
        same_type_wmean = np.full(len(base), self.global_mean_y_, dtype=float)
        same_type_med = np.full(len(base), self.global_mean_y_, dtype=float)
        for btype, (nn_model, y_sub) in self.nn_by_type_.items():
            mask = (base['broad_type'] == btype).to_numpy()
            if not mask.any():
                continue
            k_sub = min(7 + (1 if is_train else 0), len(y_sub))
            if k_sub <= (1 if is_train else 0):
                same_type_wmean[mask] = float(np.mean(y_sub))
                same_type_med[mask] = float(np.median(y_sub))
                continue
            d_sub, idx_sub = nn_model.kneighbors(coords_rad[mask], n_neighbors=k_sub)
            nb_idx = idx_sub[:, start:]
            nb_d_km = d_sub[:, start:] * 6371.0
            nb_y = y_sub[nb_idx]
            w = 1.0 / (nb_d_km + 0.15)
            same_type_wmean[mask] = np.sum(nb_y * w, axis=1) / np.sum(w, axis=1)
            same_type_med[mask] = np.median(nb_y, axis=1)
        base['knn_sametype_wmean_y'] = same_type_wmean
        base['knn_sametype_med_y'] = same_type_med
        return base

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
            smoothed_mean = (cnt * mean + smooth * global_mean) / (cnt + smooth)
            smoothed_med = (cnt * med + smooth * global_med) / (cnt + smooth)
            stats[col] = {
                'mean': smoothed_mean.to_dict(),
                'med': smoothed_med.to_dict(),
                'std': std.to_dict(),
                'log_cnt': np.log1p(cnt).to_dict(),
            }
        return stats, global_mean, global_med

    def _apply_target_stats(self, base, stats, global_mean, global_med):
        new_cols = {}
        for col in self.te_cols_:
            col_stats = stats[col]
            new_cols[f'te_mean__{col}'] = base[col].map(col_stats['mean']).fillna(global_mean)
            new_cols[f'te_med__{col}'] = base[col].map(col_stats['med']).fillna(global_med)
            if col in ('district_full', 'ward_full', 'dist_type'):
                new_cols[f'te_logcnt__{col}'] = base[col].map(col_stats['log_cnt']).fillna(0.0)
                new_cols[f'te_std__{col}'] = base[col].map(col_stats['std']).fillna(0.0)
        return pd.concat([base, pd.DataFrame(new_cols, index=base.index)], axis=1)

    def _select_final_matrix(self, base):
        return base[self.output_columns_].astype(float)

    def fit(self, X, y=None):
        self._fit_internal(X, y, return_transformed=False)
        return self

    def fit_transform(self, X, y=None):
        return self._fit_internal(X, y, return_transformed=True)

    def _fit_internal(self, X, y, return_transformed=False):
        if y is None:
            raise ValueError('RealEstateFeatureEngineer requires target y during fit')
        base = self._validate_and_extract_base(X)
        y_arr = np.asarray(y, dtype=float)
        # Note: y passed in from LogUnitPriceRegressor is ALREADY log(price / area)!
        self.train_y_unit_ = y_arr.copy()
        self.global_mean_y_ = float(np.mean(y_arr))
        self.global_med_y_ = float(np.median(y_arr))

        # 1. Fit hierarchical coordinate centroids strictly on train
        valid_coord_df = base.loc[base['latitude'].notna() & base['longitude'].notna()]
        ward_counts = valid_coord_df.groupby('ward_full').size()
        good_wards = ward_counts[ward_counts >= 3].index
        self.ward_lat_ = valid_coord_df[valid_coord_df['ward_full'].isin(good_wards)].groupby('ward_full')['latitude'].median().to_dict()
        self.ward_lon_ = valid_coord_df[valid_coord_df['ward_full'].isin(good_wards)].groupby('ward_full')['longitude'].median().to_dict()
        self.dist_lat_ = valid_coord_df.groupby('district_full')['latitude'].median().to_dict()
        self.dist_lon_ = valid_coord_df.groupby('district_full')['longitude'].median().to_dict()
        self.city_lat_ = valid_coord_df.groupby('city_province')['latitude'].median().to_dict()
        self.city_lon_ = valid_coord_df.groupby('city_province')['longitude'].median().to_dict()
        self.glob_lat_ = float(valid_coord_df['latitude'].median()) if len(valid_coord_df) else 10.8231
        self.glob_lon_ = float(valid_coord_df['longitude'].median()) if len(valid_coord_df) else 106.6297

        base = self._apply_spatial_coordinates(base)

        # 2. Fit spatial KNN index strictly on train
        coords_rad = np.radians(base[['lat_clean', 'lon_clean']].to_numpy())
        max_k = min(max(self.knn_k_list) + 1, len(base))
        self.nn_global_ = NearestNeighbors(n_neighbors=max_k, metric='haversine', n_jobs=-1)
        self.nn_global_.fit(coords_rad)

        self.nn_by_type_ = {}
        for btype in base['broad_type'].unique():
            mask = (base['broad_type'] == btype).to_numpy()
            if mask.sum() >= 3:
                k_sub = min(8, int(mask.sum()))
                nn_sub = NearestNeighbors(n_neighbors=k_sub, metric='haversine', n_jobs=-1)
                nn_sub.fit(coords_rad[mask])
                self.nn_by_type_[btype] = (nn_sub, y_arr[mask])

        # 3. Fit full-train Target Encoding maps for transform() on val/test
        self.te_cols_ = [
            'city_province', 'district_full', 'ward_full', 'street_full',
            'property_type', 'city_type', 'dist_type', 'ward_type',
            'dist_broad_type', 'legal', 'interior', 'facing', 'source',
        ]
        self.full_te_stats_, _, _ = self._fit_target_stats(base, y_arr)

        # Define output feature columns
        numeric_engineered = [
            'area', 'log_area', 'sqrt_area',
            'front_width', 'log_front_width',
            'front_road_width', 'log_front_road_width',
            'n_bedrooms', 'n_bathrooms', 'n_floors',
            'total_floor_area', 'log_total_floor_area',
            'area_per_floor', 'est_depth', 'aspect_ratio',
            'rooms_total', 'bath_bed_ratio', 'area_per_bed',
            'lat_clean', 'lon_clean',
            'rot30_lat', 'rot30_lon', 'rot60_lat', 'rot60_lon',
            'dist_to_cbd_km', 'log_dist_cbd',
            'has_coords', 'has_front_width', 'has_front_road', 'has_floors',
            'is_muaban', 'is_apartment', 'is_streetfront', 'is_villa',
            'has_title', 'kw_mat_tien', 'kw_hem', 'kw_o_to', 'kw_thang_may',
            'kw_goc', 'kw_du_an', 'kw_dong_tien', 'kw_cao_cap', 'kw_no_hau',
            'knn5_med_y', 'knn5_wmean_y', 'knn5_mean_dist_km', 'knn5_std_y',
            'knn15_med_y', 'knn15_wmean_y',
            'knn30_med_y', 'knn30_wmean_y',
            'knn_sametype_wmean_y', 'knn_sametype_med_y',
        ]
        te_generated = []
        for col in self.te_cols_:
            te_generated.append(f'te_mean__{col}')
            te_generated.append(f'te_med__{col}')
            if col in ('district_full', 'ward_full', 'dist_type'):
                te_generated.append(f'te_logcnt__{col}')
                te_generated.append(f'te_std__{col}')
        self.output_columns_ = numeric_engineered + te_generated

        if not return_transformed:
            return self

        # Leave-one-out spatial KNN for train
        base = self._compute_knn_features(base, is_train=True)

        # Strictly out-of-fold Target Encoding for train to prevent overfitting
        oof_te = pd.DataFrame(np.nan, index=base.index, columns=te_generated, dtype=float)
        n_splits = min(self.n_oof_splits, max(2, len(base) // 20))
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        for tr_idx, va_idx in kf.split(base):
            fold_stats, g_mean, g_med = self._fit_target_stats(base.iloc[tr_idx], y_arr[tr_idx])
            va_slice = self._apply_target_stats(base.iloc[va_idx].copy(), fold_stats, g_mean, g_med)
            oof_te.iloc[va_idx] = va_slice[te_generated].to_numpy()
        base = pd.concat([base, oof_te], axis=1)

        return self._select_final_matrix(base)

    def transform(self, X):
        base = self._validate_and_extract_base(X)
        base = self._apply_spatial_coordinates(base)
        base = self._compute_knn_features(base, is_train=False)
        base = self._apply_target_stats(base, self.full_te_stats_, self.global_mean_y_, self.global_med_y_)
        return self._select_final_matrix(base)


class SmartRealEstateEnsemble(BaseEstimator, RegressorMixin):
    """Diverse multi-family ensemble on log(price/area) with OOF-optimized non-negative weights."""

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
                n_estimators=220, min_samples_leaf=2, max_features=0.7,
                random_state=self.random_state, n_jobs=-1,
            )),
        ]

    @staticmethod
    def _needs_imputation(model_name):
        return model_name in ('extratrees', 'random_forest', 'ridge')

    def _compute_robust_weights(self, z_train, area_train):
        """Downweight obvious corrupted unit-error training outliers (< 5M VND/m2)."""
        ppm2 = np.exp(z_train) * 1000.0
        w = np.ones(len(z_train), dtype=float)
        if self.use_sample_weights:
            w[ppm2 < 5.0] = 0.15
            w[(ppm2 >= 5.0) & (ppm2 < 10.0)] = 0.50
            w[ppm2 > 1500.0] = 0.50
        return w

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame):
            raise TypeError('SmartRealEstateEnsemble expects a pandas DataFrame')
        y_price = np.asarray(y, dtype=float)
        area = pd.to_numeric(X['area'], errors='raise').to_numpy(dtype=float)
        if not (np.isfinite(y_price).all() and (y_price > 0).all()):
            raise ValueError('Target prices must be finite and positive')

        z_target = np.log(y_price / area)
        self.z_min_ = float(np.percentile(z_target, 0.2)) - 0.8
        self.z_max_ = float(np.percentile(z_target, 99.8)) + 0.8

        model_specs = self.models if self.models is not None else self._build_default_models()
        self.model_names_ = [name for name, _ in model_specs]

        # 1. Learn optimal non-negative blend weights via leak-free internal K-Fold OOF
        n_splits = min(self.n_oof_splits, max(2, len(X) // 100))
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        oof_preds_z = np.zeros((len(X), len(model_specs)), dtype=float)

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for tr_idx, va_idx in kf.split(X):
                X_tr_df, X_va_df = X.iloc[tr_idx], X.iloc[va_idx]
                z_tr = z_target[tr_idx]
                sw_tr = self._compute_robust_weights(z_tr, area[tr_idx])

                fe = RealEstateFeatureEngineer(random_state=self.random_state)
                X_tr_mat = fe.fit_transform(X_tr_df, z_tr).to_numpy(dtype=float)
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

        # Optimize non-negative weights directly for original-scale price MAE!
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

        # Record OOF individual & ensemble MAE for auditability
        self.oof_mae_by_model_ = {}
        for m_idx, m_name in enumerate(self.model_names_):
            p_m = np.exp(np.clip(oof_preds_z[:, m_idx], self.z_min_, self.z_max_)) * area
            self.oof_mae_by_model_[m_name] = float(mean_absolute_error(y_price, p_m))
        p_ens = np.exp(np.clip(oof_preds_z @ weights, self.z_min_, self.z_max_)) * area
        self.oof_ensemble_mae_ = float(mean_absolute_error(y_price, p_ens))

        # 2. Refit feature engineer & all base models with weight > 0 on full training fold
        self.fe_ = RealEstateFeatureEngineer(random_state=self.random_state)
        X_full_mat = self.fe_.fit_transform(X, z_target).to_numpy(dtype=float)
        self.imputer_ = SimpleImputer(strategy='median', keep_empty_features=True)
        X_full_imp = self.imputer_.fit_transform(X_full_mat)
        sw_full = self._compute_robust_weights(z_target, area)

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

    def predict(self, X):
        return self.predict_components(X)['ensemble']


class LogUnitPriceModel(BaseEstimator, RegressorMixin):
    """Single-estimator wrapper using RealEstateFeatureEngineer + log(price/area) target."""

    def __init__(self, estimator, needs_imputation=False, random_state=42, use_sample_weights=True):
        self.estimator = estimator
        self.needs_imputation = needs_imputation
        self.random_state = random_state
        self.use_sample_weights = use_sample_weights

    def fit(self, X, y):
        y_price = np.asarray(y, dtype=float)
        area = pd.to_numeric(X['area'], errors='raise').to_numpy(dtype=float)
        z_target = np.log(y_price / area)
        self.z_min_ = float(np.percentile(z_target, 0.2)) - 0.8
        self.z_max_ = float(np.percentile(z_target, 99.8)) + 0.8

        self.fe_ = RealEstateFeatureEngineer(random_state=self.random_state)
        X_mat = self.fe_.fit_transform(X, z_target).to_numpy(dtype=float)
        self.imputer_ = SimpleImputer(strategy='median', keep_empty_features=True)
        X_imp = self.imputer_.fit_transform(X_mat)

        ppm2 = np.exp(z_target) * 1000.0
        sw = np.ones(len(z_target), dtype=float)
        if self.use_sample_weights:
            sw[ppm2 < 5.0] = 0.15
            sw[(ppm2 >= 5.0) & (ppm2 < 10.0)] = 0.50
            sw[ppm2 > 1500.0] = 0.50

        self.model_ = clone(self.estimator)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            X_fit = X_imp if self.needs_imputation else X_mat
            try:
                self.model_.fit(X_fit, z_target, sample_weight=sw)
            except TypeError:
                self.model_.fit(X_fit, z_target)
        return self

    def predict(self, X):
        area = pd.to_numeric(X['area'], errors='raise').to_numpy(dtype=float)
        X_mat = self.fe_.transform(X).to_numpy(dtype=float)
        X_pred = self.imputer_.transform(X_mat) if self.needs_imputation else X_mat
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pz = np.clip(self.model_.predict(X_pred), self.z_min_, self.z_max_)
        return np.exp(pz) * area
