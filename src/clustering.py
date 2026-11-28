
"""
Modul implementasi algoritma K-Means.

Parameter mengikuti rancangan penelitian TK 1:
- K: 2 sampai 10
- init: k-means++
- n_init: 20
- max_iter: 300
- tol: 0.0001
- algorithm: lloyd
- random_state: 0 sampai 9
"""

import numbers

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans


# Parameter utama penelitian.
K_VALUES = list(range(2, 11))
RANDOM_STATES = list(range(10))

KMEANS_PARAMETERS = {
    "init": "k-means++",
    "n_init": 20,
    "max_iter": 300,
    "tol": 1e-4,
    "algorithm": "lloyd",
}


def get_clustering_configurations():
    """
    Mengembalikan konfigurasi K-Means penelitian.
    """
    return {
        "k_values": K_VALUES.copy(),
        "random_states": RANDOM_STATES.copy(),
        "parameters": KMEANS_PARAMETERS.copy(),
    }

def _is_integer(value):
    """
    Memeriksa apakah nilai berupa bilangan bulat (termasuk tipe NumPy).
    """
    return (
        isinstance(value, numbers.Integral)
        and not isinstance(value, bool)
    )

def validate_clustering_input(X, n_clusters, random_state):
    """
    Memeriksa data dan parameter sebelum pemodelan.
    """
    if not isinstance(X, (pd.DataFrame, np.ndarray)):
        raise TypeError(
            "Input clustering harus berupa DataFrame atau NumPy array."
        )

    if X.ndim != 2:
        raise ValueError("Data harus memiliki dua dimensi.")

    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("Data clustering tidak boleh kosong.")

    if not np.isfinite(np.asarray(X, dtype=float)).all():
        raise ValueError(
            "Data mengandung nilai NaN atau tak hingga."
        )

    if not _is_integer(n_clusters):
        raise ValueError("Jumlah cluster harus berupa bilangan bulat.")

    if n_clusters < 2:
        raise ValueError("Jumlah cluster minimal adalah 2.")

    if n_clusters >= X.shape[0]:
        raise ValueError(
            "Jumlah cluster harus lebih kecil daripada jumlah data."
        )

    if not _is_integer(random_state) or random_state < 0:
        raise ValueError("Random state harus berupa bilangan bulat nonnegatif.")


def run_kmeans(X, n_clusters, random_state=0):
    """
    Melatih model K-Means dan menghasilkan label cluster.

    Parameters
    ----------
    X : pandas.DataFrame atau numpy.ndarray
        Data yang sudah melalui preprocessing dan scaling.
    n_clusters : int
        Jumlah cluster yang akan dibentuk.
    random_state : int
        Seed untuk pengujian kestabilan model.

    Returns
    -------
    tuple
        Model K-Means dan label hasil clustering.
    """
    validate_clustering_input(
        X,
        n_clusters,
        random_state
    )

    model = KMeans(
        n_clusters=n_clusters,
        init=KMEANS_PARAMETERS["init"],
        n_init=KMEANS_PARAMETERS["n_init"],
        max_iter=KMEANS_PARAMETERS["max_iter"],
        tol=KMEANS_PARAMETERS["tol"],
        algorithm=KMEANS_PARAMETERS["algorithm"],
        random_state=random_state,
    )

    labels = model.fit_predict(X)

    return model, labels


def get_cluster_sizes(labels):
    """
    Menghitung jumlah anggota pada setiap cluster.
    """
    labels = np.asarray(labels)

    if labels.size == 0:
        raise ValueError("Label cluster kosong.")

    unique_labels, counts = np.unique(
        labels,
        return_counts=True
    )

    return {
        int(label): int(count)
        for label, count in zip(unique_labels, counts)
    }
