
"""
Modul evaluasi hasil clustering K-Means.

Metrik:
- Inertia: semakin kecil semakin baik.
- Silhouette Score: semakin tinggi semakin baik.
- Davies-Bouldin Index: semakin kecil semakin baik.
"""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
)


def evaluate_clustering(X, labels, model=None):
    """
    Menghitung metrik evaluasi hasil clustering.

    Parameters
    ----------
    X : pandas.DataFrame atau numpy.ndarray
        Data yang digunakan untuk clustering.
    labels : array-like
        Label cluster hasil K-Means.
    model : sklearn.cluster.KMeans, optional
        Model K-Means untuk mengambil nilai inertia.

    Returns
    -------
    dict
        Hasil evaluasi Inertia, Silhouette Score, dan DBI.
    """
    X_array = np.asarray(X, dtype=float)
    labels_array = np.asarray(labels)

    if X_array.ndim != 2 or X_array.shape[0] == 0:
        raise ValueError("Data evaluasi harus berupa matriks dua dimensi.")

    if not np.isfinite(X_array).all():
        raise ValueError("Data mengandung NaN atau nilai tak hingga.")

    if len(labels_array) != len(X_array):
        raise ValueError(
            "Jumlah label cluster tidak sama dengan jumlah data."
        )

    unique_labels = np.unique(labels_array)
    n_clusters = len(unique_labels)
    n_samples = len(X_array)

    if n_clusters < 2:
        raise ValueError(
            "Evaluasi membutuhkan minimal dua cluster."
        )

    if n_clusters >= n_samples:
        raise ValueError(
            "Jumlah cluster harus lebih kecil daripada jumlah data."
        )

    # Menghitung Silhouette Score.
    silhouette = silhouette_score(
        X_array,
        labels_array,
        metric="euclidean",
    )

    # Menghitung Davies-Bouldin Index.
    dbi = davies_bouldin_score(
        X_array,
        labels_array,
    )

    # Inertia diambil langsung dari model K-Means.
    inertia = None

    if model is not None:
        if not hasattr(model, "inertia_"):
            raise ValueError(
                "Model tidak memiliki atribut inertia_."
            )

        inertia = float(model.inertia_)

    return {
        "inertia": inertia,
        "silhouette_score": float(silhouette),
        "davies_bouldin_index": float(dbi),
        "n_clusters": int(n_clusters),
        "n_samples": int(n_samples),
    }


def evaluate_multiple_metrics(X, labels, model=None):
    """
    Alias fungsi evaluasi untuk memudahkan pemanggilan.
    """
    return evaluate_clustering(X, labels, model)
