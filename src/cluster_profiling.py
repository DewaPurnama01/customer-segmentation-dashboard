
"""
Modul profiling cluster nasabah.

Digunakan untuk:
- Menghitung jumlah dan persentase anggota cluster.
- Menghitung rata-rata karakteristik setiap cluster.
- Menghitung median karakteristik setiap cluster.
- Menghasilkan ringkasan profil cluster.

Profiling menggunakan data asli agar hasilnya
mudah diinterpretasikan dalam konteks nasabah.
"""

import pandas as pd
import numpy as np


def create_clustered_dataset(original_df, labels):
    """
    Menggabungkan data asli dengan label cluster.

    Data asli tidak diubah.
    """
    if not isinstance(original_df, pd.DataFrame):
        raise TypeError("Input harus berupa pandas DataFrame.")

    labels = np.asarray(labels)

    if len(original_df) != len(labels):
        raise ValueError(
            "Jumlah label cluster harus sama dengan jumlah baris data."
        )

    if len(labels) == 0:
        raise ValueError("Label cluster tidak boleh kosong.")

    result_df = original_df.copy(deep=True)
    result_df["Cluster"] = labels

    return result_df


def get_cluster_distribution(clustered_df):
    """
    Menghitung jumlah dan persentase nasabah setiap cluster.
    """
    if "Cluster" not in clustered_df.columns:
        raise ValueError("Kolom Cluster tidak ditemukan.")

    distribution = (
        clustered_df["Cluster"]
        .value_counts()
        .sort_index()
        .rename("Jumlah Nasabah")
        .to_frame()
    )

    distribution["Persentase (%)"] = (
        distribution["Jumlah Nasabah"]
        / len(clustered_df)
        * 100
    ).round(2)

    return distribution


def get_cluster_profile(clustered_df):
    """
    Menghitung rata-rata dan median fitur numerik
    untuk setiap cluster.

    Kolom ID tidak disertakan karena hanya merupakan
    identitas nasabah, bukan karakteristik.
    """
    if "Cluster" not in clustered_df.columns:
        raise ValueError("Kolom Cluster tidak ditemukan.")

    excluded_columns = [
        "ID",
        "ZIP Code",
    ]

    numeric_columns = clustered_df.select_dtypes(
        include=np.number
    ).columns.tolist()

    profile_columns = [
        column for column in numeric_columns
        if column not in excluded_columns
        and column != "Cluster"
    ]

    if not profile_columns:
        raise ValueError("Tidak ditemukan kolom numerik untuk profiling.")

    mean_profile = (
        clustered_df
        .groupby("Cluster")[profile_columns]
        .mean()
        .round(2)
    )

    median_profile = (
        clustered_df
        .groupby("Cluster")[profile_columns]
        .median()
        .round(2)
    )

    return {
        "mean": mean_profile,
        "median": median_profile,
    }


def generate_cluster_summary(clustered_df):
    """
    Menghasilkan ringkasan jumlah anggota dan
    rata-rata karakteristik setiap cluster.
    """
    distribution = get_cluster_distribution(clustered_df)
    profiles = get_cluster_profile(clustered_df)

    summary = {
        "total_customers": len(clustered_df),
        "total_clusters": clustered_df["Cluster"].nunique(),
        "distribution": distribution,
        "mean_profile": profiles["mean"],
        "median_profile": profiles["median"],
    }

    return summary
