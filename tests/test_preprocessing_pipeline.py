"""Regresi preprocessing: 12 kombinasi FS1-FS4 x P1-P3."""
import unittest
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from src.feature_selection import select_features
from src.scaling import preprocess_features, transform_data

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "Bank_Personal_Loan_Modelling.csv"


class TestPreprocessingPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(DATA)

    def test_all_12_feature_preprocessing_scenarios(self):
        for fs in ("FS1", "FS2", "FS3", "FS4"):
            for pp in ("P1", "P2", "P3"):
                with self.subTest(feature_set=fs, preprocessing=pp):
                    selected = select_features(self.df, fs)
                    transformed, scaler = preprocess_features(selected, pp)
                    self.assertEqual(transformed.shape, selected.shape)
                    self.assertEqual(list(transformed.columns), list(selected.columns))
                    self.assertTrue(np.isfinite(transformed.to_numpy(dtype=float)).all())
                    binary = [c for c in transformed if c in ["Securities Account", "CD Account", "Online", "CreditCard"]]
                    for col in binary:
                        self.assertTrue(transformed[col].isin([0, 1]).all())
                    replay = transform_data(selected, scaler, pp)
                    np.testing.assert_allclose(replay.to_numpy(), transformed.to_numpy(), rtol=1e-10, atol=1e-10)

    def test_negative_financial_values_rejected_for_every_scenario(self):
        base = select_features(self.df, "FS1").head(10).copy()
        base.iloc[0, base.columns.get_loc("Income")] = -1
        for pp in ("P1", "P2", "P3"):
            with self.subTest(preprocessing=pp):
                with self.assertRaisesRegex(ValueError, "negatif"):
                    preprocess_features(base, pp)

    def test_input_is_not_mutated(self):
        original = select_features(self.df, "FS3").head(25)
        snapshot = original.copy(deep=True)
        preprocess_features(original, "P3")
        pd.testing.assert_frame_equal(original, snapshot)

    def test_transform_rejects_wrong_scaler(self):
        selected = select_features(self.df, "FS1").head(30)
        _, scaler = preprocess_features(selected, "P1")
        with self.assertRaisesRegex(ValueError, "tidak sesuai"):
            transform_data(selected, scaler, "P2")

    def test_transform_rejects_different_column_order(self):
        selected = select_features(self.df, "FS1").head(30)
        _, scaler = preprocess_features(selected, "P1")
        with self.assertRaisesRegex(ValueError, "Urutan atau nama kolom"):
            transform_data(selected[selected.columns[::-1]], scaler, "P1")


if __name__ == "__main__":
    unittest.main()
