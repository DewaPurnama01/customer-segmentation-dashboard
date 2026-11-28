"""Implementasi K-Medoids menggunakan FasterPAM.

Modul ini terpisah dari src.clustering agar implementasi K-Means yang
sudah digunakan pada 1.080 eksperimen tetap tidak berubah.

Catatan memori:
Untuk n observasi, matriks jarak penuh berukuran n x n. Pada 5.000
observasi dengan float64, matriks tersebut membutuhkan sekitar 200 MB.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import kmedoids
from sklearn.metrics import pairwise_distances
from threadpoolctl import threadpool_limits


def validate_kmedoids_input(X, n_clusters: int, random_state: int = 0) -> np.ndarray:
    """Validasi masukan dan mengembalikan matriks numerik."""
    if not isinstance(X, (pd.DataFrame, np.ndarray)):
        raise TypeError("Input K-Medoids harus berupa DataFrame atau NumPy array.")

    values = np.asarray(X, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("Data K-Medoids harus memiliki dua dimensi.")
    if values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("Data K-Medoids tidak boleh kosong.")
    if not np.isfinite(values).all():
        raise ValueError("Data K-Medoids mengandung NaN atau nilai tak hingga.")
    if isinstance(n_clusters, bool) or not isinstance(n_clusters, (int, np.integer)):
        raise TypeError("Jumlah cluster harus berupa bilangan bulat.")
    if n_clusters < 2:
        raise ValueError("Jumlah cluster minimal adalah 2.")
    if n_clusters >= values.shape[0]:
        raise ValueError("Jumlah cluster harus lebih kecil daripada jumlah data.")
    if isinstance(random_state, bool) or not isinstance(random_state, (int, np.integer)):
        raise TypeError("Random state harus berupa bilangan bulat.")
    if random_state < 0:
        raise ValueError("Random state tidak boleh negatif.")
    return values


def run_kmedoids(
    X,
    n_clusters: int = 3,
    random_state: int = 0,
    max_iter: int = 300,
):
    """Jalankan K-Medoids FasterPAM.

    Returns
    -------
    tuple
        (result, labels, distance_matrix). `result` adalah objek hasil
        FasterPAM, `labels` adalah label cluster, dan `distance_matrix`
        adalah matriks jarak Euclidean yang dapat dipakai ulang untuk
        menghitung Silhouette dengan metric='precomputed'.
    """
    values = validate_kmedoids_input(X, n_clusters, random_state)

    # Satu thread membatasi oversubscription dan menjaga proses lebih stabil.
    with threadpool_limits(limits=1):
        distances = pairwise_distances(values, metric="euclidean")
        distances = np.asarray(distances, dtype=np.float64)
        np.fill_diagonal(distances, 0.0)

        result = kmedoids.fasterpam(
            distances,
            medoids=int(n_clusters),
            max_iter=int(max_iter),
            init="random",
            random_state=int(random_state),
            n_cpu=1,
        )

    labels = np.asarray(result.labels, dtype=int)
    if labels.shape[0] != values.shape[0]:
        raise RuntimeError("Jumlah label K-Medoids tidak sesuai dengan jumlah data.")
    if len(np.unique(labels)) < 2:
        raise RuntimeError("K-Medoids menghasilkan kurang dari dua cluster.")

    return result, labels, distances
