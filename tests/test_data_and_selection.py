from pathlib import Path
import hashlib
import json
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from eda_helpers import missing_summary
from model_runtime import validate_artifact_runtime
from project_data import ANALYSIS_DATA, load_analysis_data
from train import summarize_development_scores

ROOT = Path(__file__).resolve().parents[1]


class DataAndSelectionTests(unittest.TestCase):
    def test_analysis_and_ui_use_reviewed_price_labels_without_dropping_records(self):
        import streamlit_app
        reviewed = load_analysis_data(ROOT).set_index('record_id')
        canonical = pd.read_csv(ROOT / 'data/processed/canonical_all.csv', low_memory=False)
        self.assertEqual(set(reviewed.index), set(canonical.record_id))
        audit = pd.read_csv(ROOT / 'data/processed/monthly_fold/price_label_review.csv')
        corrected = audit[audit.auto_corrected.astype(str).str.lower().eq('true')]
        for row in corrected.itertuples():
            self.assertAlmostEqual(reviewed.loc[row.record_id, 'price'], row.new_price)
        pd.testing.assert_frame_equal(streamlit_app.data().set_index('record_id'), reviewed)

    def test_unknown_interior_is_missing_but_unfurnished_is_known(self):
        result = missing_summary(pd.DataFrame({'interior': ['Chưa rõ', 'Không nội thất', None]}))
        self.assertEqual(result.loc['interior', 'missing_or_unknown'], 2)

    def test_selection_ignores_test_scores_and_posthoc_scope(self):
        rows = []
        for model, dev_error, test_error in [('A', 1, 100), ('B', 2, 0)]:
            for fold in (1, 2, 3):
                for scope in ('full_unfiltered', 'iqr_reference'):
                    error = dev_error if fold < 3 else test_error
                    if scope == 'iqr_reference':
                        error = 100 - error
                    rows.append(dict(model=model, fold=fold, scope=scope,
                        mae_billion=error, median_absolute_error_billion=error,
                        mdape_pct=error, r2_log_price=0))
        self.assertEqual(summarize_development_scores(pd.DataFrame(rows)).iloc[0]['model'], 'A')
        with self.assertRaises(ValueError):
            summarize_development_scores(pd.DataFrame(rows).query('fold != 2'))

    def test_model_hashes_include_actual_monthly_training_and_test_inputs(self):
        metadata = json.loads((ROOT / 'modelling/metadata.json').read_text(encoding='utf-8'))
        required = [ANALYSIS_DATA.as_posix(),
                    'data/processed/monthly_fold/fold_3/train_full.csv',
                    'data/processed/monthly_fold/fold_3/validation_full.csv']
        for name in required:
            self.assertEqual(metadata['dataset_hashes'][name], hashlib.sha256((ROOT / name).read_bytes()).hexdigest())

    def test_runtime_mismatch_has_actionable_error(self):
        with patch('model_runtime.version', return_value='incompatible'):
            with self.assertRaisesRegex(RuntimeError, 'requirements.txt'):
                validate_artifact_runtime(ROOT / 'modelling/metadata.json')

    def test_component_serving_matches_ensemble_component(self):
        obj = joblib.load(ROOT / 'modelling/model.joblib')
        ensemble = getattr(obj['model'], 'ensemble', obj['model'])
        frame = pd.read_csv(ROOT / 'data/processed/monthly_fold/fold_3/validation_full.csv', low_memory=False)
        # Include late Muaban records that the former head(8) test missed.
        probe = frame.iloc[[0, 360, 466, 1089, len(frame)-1]][obj['input_columns']]
        components = ensemble.predict_components(probe)
        for name in ('lgbm_l2', 'xgb_l2'):
            np.testing.assert_allclose(ensemble.predict_component(probe, name), components[name], rtol=1e-7)


if __name__ == '__main__':
    unittest.main()
