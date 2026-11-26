"""
Tes validasi input pada modul clustering.

Cara menjalankan dari folder utama proyek:
    python -m unittest tests.test_clustering_validation -v
"""

import unittest

import numpy as np
import pandas as pd

from src.clustering import run_kmeans


class TestClusteringValidation(unittest.TestCase):
    """Menguji validasi parameter pada run_kmeans."""

    def setUp(self):
        rng = np.random.RandomState(0)
        self.X = pd.DataFrame(rng.randn(50, 3))

    def test_k_integer_biasa_diterima(self):
        model, labels = run_kmeans(self.X, 3, 0)
        self.assertEqual(len(labels), 50)

    def test_k_numpy_integer_diterima(self):
        model, labels = run_kmeans(self.X, np.int64(3), np.int64(1))
        self.assertEqual(len(set(labels)), 3)

    def test_k_di_bawah_dua_ditolak(self):
        with self.assertRaisesRegex(ValueError, "minimal adalah 2"):
            run_kmeans(self.X, 1, 0)

    def test_k_boolean_ditolak(self):
        with self.assertRaisesRegex(ValueError, "bilangan bulat"):
            run_kmeans(self.X, True, 0)

    def test_k_desimal_ditolak(self):
        with self.assertRaisesRegex(ValueError, "bilangan bulat"):
            run_kmeans(self.X, 2.0, 0)

    def test_k_tidak_boleh_melebihi_jumlah_data(self):
        with self.assertRaisesRegex(ValueError, "lebih kecil"):
            run_kmeans(self.X, 60, 0)

    def test_random_state_negatif_ditolak(self):
        with self.assertRaisesRegex(ValueError, "nonnegatif"):
            run_kmeans(self.X, 3, -1)

    def test_data_kosong_ditolak(self):
        with self.assertRaisesRegex(ValueError, "tidak boleh kosong"):
            run_kmeans(pd.DataFrame(), 3, 0)

    def test_data_mengandung_nan_ditolak(self):
        X_nan = self.X.copy()
        X_nan.iloc[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN"):
            run_kmeans(X_nan, 3, 0)


if __name__ == "__main__":
    unittest.main()