from pathlib import Path
import unittest

import pandas as pd

from monthly_fold_utils import GROUP_COLUMN, TIME_COLUMN, filter_iqr_outliers, filter_model_rows, isolate_validation_groups
from rebuild_monthly_fold import OUTPUT, clean_coordinates, review_and_correct_price_labels


class ModelEligibilityTests(unittest.TestCase):
    def test_coordinate_cleanup_keeps_valid_pairs_and_nulls_invalid_or_incomplete_pairs(self):
        frame = pd.DataFrame({
            "latitude": [10.8, 0, 21.0, None],
            "longitude": [106.7, 0, None, 105.8],
        })

        cleaned, invalid_count = clean_coordinates(frame)

        self.assertEqual(invalid_count, 1)
        self.assertEqual(cleaned.loc[0, "latitude"], 10.8)
        self.assertTrue(cleaned.loc[1:, ["latitude", "longitude"]].isna().all(axis=1).all())

    def test_filters_ineligible_and_invalid_rows_but_keeps_extremes(self):
        frame = pd.DataFrame({
            "record_id": ["valid", "ineligible", "extreme", "no_price", "no_area", "bad_date"],
            "eligible_for_model": [True, False, True, True, True, True],
            "price": [10, 10, 600, 0, 10, 10],
            "area": [100, 100, 3000, 100, None, 100],
            "posted_date": ["2026-08-01"] * 5 + ["invalid"],
        })

        result = filter_model_rows(frame)

        self.assertEqual(result["record_id"].tolist(), ["valid", "extreme"])

    def test_unrecognized_eligibility_value_raises(self):
        frame = pd.DataFrame({
            "record_id": ["record"],
            "eligible_for_model": ["unknown"],
            "price": [10],
            "area": [100],
            "posted_date": ["2026-08-01"],
        })

        with self.assertRaisesRegex(ValueError, "Unrecognized eligible_for_model"):
            filter_model_rows(frame)

    def test_duplicate_eligible_record_ids_raise(self):
        frame = pd.DataFrame({
            "record_id": ["duplicate", "duplicate"],
            "eligible_for_model": [True, True],
            "price": [10, 20],
            "area": [100, 200],
            "posted_date": ["2026-08-01", "2026-09-01"],
        })

        with self.assertRaisesRegex(ValueError, "duplicate record_id"):
            filter_model_rows(frame)

    def test_iqr_bounds_are_learned_from_train_and_applied_to_validation(self):
        train = pd.DataFrame({
            "price": [1, 2, 3, 4, 5, 1000],
            "area": [10, 20, 30, 40, 50, 60],
        })
        validation = pd.DataFrame({
            "price": [3, 4],
            "area": [30, 1000],
        })

        train_filtered, validation_filtered, train_removed, validation_removed, _ = (
            filter_iqr_outliers(train, validation)
        )

        self.assertEqual(train_removed, 1)
        self.assertEqual(validation_removed, 1)
        self.assertEqual(train_filtered["price"].tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(validation_filtered["price"].tolist(), [3])

    def test_corrects_price_unit_only_when_title_has_one_matching_amount(self):
        frame = pd.DataFrame({
            "record_id": ["clear", "ambiguous"],
            "raw__price": ["44,95 triệu", "24,9 triệu"],
            "price": [0.04495, 0.0249],
            "price_status": ["parsed_total", "parsed_total"],
            "title": [
                "Bán nhà chỉ 45 tỷ",
                "Bán nhà giá 24,9 tỷ, từ giá cũ 24,95 tỷ",
            ],
        })

        cleaned, audit = review_and_correct_price_labels(frame)

        self.assertAlmostEqual(cleaned.loc[0, "price"], 44.95)
        self.assertEqual(cleaned.loc[0, "price_status"], "corrected_title_unit_mismatch")
        self.assertAlmostEqual(cleaned.loc[1, "price"], 0.0249)
        self.assertEqual(audit.loc[0, "review_status"], "auto_corrected")
        self.assertEqual(audit.loc[1, "review_status"], "manual_review_required")

    def test_isolate_validation_groups_removes_all_overlapping_groups(self):
        train = pd.DataFrame({
            "record_id": ["a", "b"],
            GROUP_COLUMN: ["g1", "g2"],
        })
        val = pd.DataFrame({
            "record_id": ["c", "d", "e"],
            GROUP_COLUMN: ["g2", "g3", "g1"],
        })
        isolated, removed, overlap_groups = isolate_validation_groups(train, val)
        self.assertEqual(removed, 2)
        self.assertEqual(overlap_groups, 2)
        self.assertEqual(isolated["record_id"].tolist(), ["d"])
        self.assertTrue(set(train[GROUP_COLUMN]).isdisjoint(set(isolated[GROUP_COLUMN])))

    def test_exported_monthly_folds_have_zero_group_overlap_and_strict_chronology(self):
        for name in ("fold_1", "fold_2", "fold_3"):
            folder = OUTPUT / name
            for tr_file, va_file in (("train_full.csv", "validation_full.csv"), ("train.csv", "validation.csv")):
                tr = pd.read_csv(folder / tr_file, low_memory=False)
                va = pd.read_csv(folder / va_file, low_memory=False)
                self.assertTrue(set(tr[GROUP_COLUMN].dropna()).isdisjoint(set(va[GROUP_COLUMN].dropna())))
                self.assertLess(pd.to_datetime(tr[TIME_COLUMN]).max(), pd.to_datetime(va[TIME_COLUMN]).min())


if __name__ == "__main__":
    unittest.main()
