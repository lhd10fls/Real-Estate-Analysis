from pathlib import Path
import unittest
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from ml_pipeline import (
    FEATURES,
    RealEstateFeatureEngineer,
    canonicalize_district,
    make_model,
    prepare_inputs,
)

ROOT = Path(__file__).resolve().parents[1]


class PipelineTests(unittest.TestCase):
    def test_train_only_imputation(self):
        sample = pd.read_csv(ROOT / 'data/processed/monthly_fold/fold_3/train_full.csv', low_memory=False).head(50)
        x = sample[FEATURES].copy()
        y = sample['price'].copy()
        x.loc[x.index[:5], 'front_width'] = np.nan
        model = make_model(Ridge(solver='lsqr', alpha=10), True).fit(x, y)
        imputer = model.regressor_.named_steps['preprocess'].named_transformers_['numeric'].named_steps['impute']
        before = imputer.statistics_.copy()
        unseen = x.iloc[:1].copy()
        unseen['city_province'] = 'Unseen city'
        unseen['front_width'] = 9.9
        self.assertTrue(np.isfinite(model.predict(unseen)).all())
        np.testing.assert_array_equal(before, imputer.statistics_)
        self.assertAlmostEqual(before[1], x.front_width.median())

    def test_input_validation(self):
        x = pd.read_csv(ROOT / 'data/processed/monthly_fold/fold_3/train_full.csv', low_memory=False)[FEATURES].head(1)
        with self.assertRaises(ValueError):
            prepare_inputs(x.drop(columns='area'))
        x['area'] = -1
        with self.assertRaises(ValueError):
            prepare_inputs(x)

    def test_artifact_prediction_parity(self):
        model_path = ROOT / 'modelling/model.joblib'
        self.assertLess(model_path.stat().st_size, 100 * 1024 * 1024)
        obj = joblib.load(model_path)
        x = pd.read_csv(ROOT / 'data/processed/monthly_fold/fold_3/validation_full.csv', low_memory=False).head(8)
        predictions = pd.read_csv(ROOT / 'reports/test_predictions.csv').head(8)
        self.assertEqual(x['record_id'].tolist(), predictions['record_id'].tolist())
        in_cols = obj.get('input_columns', FEATURES)
        inputs = np.zeros((len(x), 1)) if obj['baseline'] else x[in_cols]
        batch = obj['model'].predict(inputs)
        np.testing.assert_allclose(batch, predictions[obj['name']].to_numpy(), rtol=1e-6)
        first = inputs[:1] if obj['baseline'] else inputs.iloc[:1]
        np.testing.assert_allclose(obj['model'].predict(first)[0], batch[0], rtol=1e-6)
        self.assertTrue(obj['returns_original_price'])

    def test_label_change_does_not_change_same_group_features(self):
        tr = pd.read_csv(ROOT / 'data/processed/monthly_fold/fold_1/train_full.csv', low_memory=False).head(250)
        z = np.log(tr['price'].to_numpy(dtype=float) / tr['area'].to_numpy(dtype=float))
        groups = tr['candidate_group_id'].to_numpy()

        fe1 = RealEstateFeatureEngineer(n_oof_splits=5, random_state=42)
        X1 = fe1.fit_transform(tr, z, groups=groups)
        self.assertNotIn('candidate_group_id', X1.columns)

        # Perturb a Muaban row (which shares imputed centroid coordinates with many other rows)
        mb_positions = np.flatnonzero(tr['source'].to_numpy() == 'muaban')
        target_pos = int(mb_positions[0]) if len(mb_positions) else 0
        z_mod = z.copy()
        z_mod[target_pos] += 5.0
        fe2 = RealEstateFeatureEngineer(n_oof_splits=5, random_state=42)
        X2 = fe2.fit_transform(tr, z_mod, groups=groups)

        same_group_mask = groups == groups[target_pos]
        pd.testing.assert_frame_equal(X1.loc[same_group_mask], X2.loc[same_group_mask], check_exact=True)

    def test_hierarchical_geospatial_imputation_and_district_alignment(self):
        self.assertEqual(canonicalize_district('Hồ Chí Minh', 'Thủ Đức - Quận 2'), 'Hồ Chí Minh | 2')
        self.assertEqual(canonicalize_district('Hồ Chí Minh', '2'), 'Hồ Chí Minh | 2')
        train_df = pd.DataFrame({
            'area': [80.0, 90.0, 70.0, 100.0, 85.0, 75.0],
            'front_width': [5.0, 5.5, 4.5, 6.0, 5.0, 4.8],
            'n_bedrooms': [3, 3, 2, 4, 3, 2],
            'n_bathrooms': [2, 2, 2, 3, 2, 2],
            'n_floors': [3, 4, 2, 4, 3, 2],
            'city_province': ['Hà Nội', 'Hà Nội', 'Hà Nội', 'Hồ Chí Minh', 'Hồ Chí Minh', 'Hồ Chí Minh'],
            'district': ['Cầu Giấy', 'Cầu Giấy', 'Hoàn Kiếm', '2', '2', '1'],
            'property_type': ['Nhà riêng'] * 6,
            'legal': ['Sổ riêng'] * 6,
            'interior': ['Đầy đủ'] * 6,
            'latitude': [21.03, 21.04, 21.02, 10.78, 10.79, 10.77],
            'longitude': [105.79, 105.80, 105.85, 106.74, 106.75, 106.70],
        })
        z_y = np.log(np.array([10.0, 12.0, 15.0, 14.0, 16.0, 20.0]) / train_df['area'].to_numpy())
        fe = RealEstateFeatureEngineer(n_oof_splits=2, random_state=42)
        fe.fit_transform(train_df, z_y)
        query = train_df.iloc[:1].copy()
        query['latitude'] = np.nan
        query['longitude'] = np.nan
        transformed = fe.transform(query)
        self.assertGreater(float(transformed['lat_clean'].iloc[0]), 20.5)
        self.assertLess(float(transformed['dist_to_cbd_km'].iloc[0]), 15.0)


if __name__ == '__main__':
    unittest.main()
