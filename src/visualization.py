
"""
Modul visualisasi hasil eksperimen K-Means.

Visualisasi:
1. Elbow Curve
2. Silhouette Score
3. Davies-Bouldin Index
4. Perbandingan Feature Set
5. Perbandingan Preprocessing
6. Distribusi Cluster

Input utama:
results/experiments/experiment_results.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# =========================================================
# KONFIGURASI
# =========================================================

RESULTS_FILE = Path(
    "results/experiments/experiment_results.csv"
)

FIGURES_DIR = Path("results/figures")

sns.set_theme(style="whitegrid")


# =========================================================
# MEMUAT DAN MEMVALIDASI HASIL EKSPERIMEN
# =========================================================

def load_experiment_results(file_path=RESULTS_FILE):
    """
    Memuat dan memvalidasi hasil eksperimen dari CSV.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"File hasil eksperimen tidak ditemukan: {file_path}"
        )

    df = pd.read_csv(file_path)

    required_columns = [
        "experiment_id",
        "feature_set",
        "preprocessing",
        "n_clusters",
        "random_state",
        "cluster_sizes",
        "inertia",
        "silhouette_score",
        "davies_bouldin_index",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Kolom berikut tidak ditemukan: {missing_columns}"
        )

    if df.empty:
        raise ValueError("File hasil eksperimen kosong.")

    metric_columns = [
        "inertia",
        "silhouette_score",
        "davies_bouldin_index",
    ]

    if df[metric_columns].isnull().any().any():
        raise ValueError(
            "Hasil eksperimen memiliki nilai metrik kosong."
        )

    if not np.isfinite(
        df[metric_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Hasil eksperimen memiliki nilai metrik tidak valid."
        )

    return df


# =========================================================
# MENYIAPKAN FOLDER VISUALISASI
# =========================================================

def prepare_figure_directory(output_dir=FIGURES_DIR):
    """
    Membuat folder penyimpanan gambar jika belum tersedia.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    return output_dir


# =========================================================
# 1. ELBOW CURVE
# =========================================================

def plot_elbow_curve(
    df,
    feature_set,
    preprocessing,
    output_dir=FIGURES_DIR,
    show=True,
):
    """
    Membuat Elbow Curve berdasarkan nilai Inertia.

    K yang digunakan adalah 2 sampai 10.
    """

    subset = df[
        (df["feature_set"] == feature_set)
        & (df["preprocessing"] == preprocessing)
    ]

    if subset.empty:
        raise ValueError("Tidak ada data untuk konfigurasi tersebut.")

    # Rata-rata Inertia dari 10 random state.
    summary = (
        subset.groupby("n_clusters")["inertia"]
        .mean()
        .reset_index()
        .sort_values("n_clusters")
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.lineplot(
        data=summary,
        x="n_clusters",
        y="inertia",
        marker="o",
        linewidth=2,
        ax=ax,
    )

    ax.set_title(
        f"Elbow Curve - {feature_set} - {preprocessing}",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Jumlah Cluster (K)")
    ax.set_ylabel("Rata-rata Inertia")
    ax.set_xticks(range(2, 11))

    fig.tight_layout()

    output_dir = prepare_figure_directory(output_dir)

    filename = (
        f"elbow_{feature_set}_{preprocessing}.png"
    )

    fig.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight",
    )

    if show:
        plt.show()

    plt.close(fig)

    return summary


# =========================================================
# 2. SILHOUETTE SCORE
# =========================================================

def plot_silhouette_score(
    df,
    feature_set,
    preprocessing,
    output_dir=FIGURES_DIR,
    show=True,
):
    """
    Membuat grafik Silhouette Score berdasarkan K.
    """

    subset = df[
        (df["feature_set"] == feature_set)
        & (df["preprocessing"] == preprocessing)
    ]

    if subset.empty:
        raise ValueError("Tidak ada data untuk konfigurasi tersebut.")

    summary = (
        subset.groupby("n_clusters")["silhouette_score"]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values("n_clusters")
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.errorbar(
        summary["n_clusters"],
        summary["mean"],
        yerr=summary["std"],
        marker="o",
        capsize=4,
        linewidth=2,
    )

    ax.set_title(
        f"Silhouette Score - {feature_set} - {preprocessing}",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Jumlah Cluster (K)")
    ax.set_ylabel("Rata-rata Silhouette Score")
    ax.set_xticks(range(2, 11))

    fig.tight_layout()

    output_dir = prepare_figure_directory(output_dir)

    filename = (
        f"silhouette_{feature_set}_{preprocessing}.png"
    )

    fig.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight",
    )

    if show:
        plt.show()

    plt.close(fig)

    return summary


# =========================================================
# 3. DAVIES-BOULDIN INDEX
# =========================================================

def plot_davies_bouldin(
    df,
    feature_set,
    preprocessing,
    output_dir=FIGURES_DIR,
    show=True,
):
    """
    Membuat grafik Davies-Bouldin Index berdasarkan K.
    """

    subset = df[
        (df["feature_set"] == feature_set)
        & (df["preprocessing"] == preprocessing)
    ]

    if subset.empty:
        raise ValueError("Tidak ada data untuk konfigurasi tersebut.")

    summary = (
        subset.groupby("n_clusters")["davies_bouldin_index"]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values("n_clusters")
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.errorbar(
        summary["n_clusters"],
        summary["mean"],
        yerr=summary["std"],
        marker="o",
        capsize=4,
        linewidth=2,
    )

    ax.set_title(
        f"Davies-Bouldin Index - {feature_set} - {preprocessing}",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Jumlah Cluster (K)")
    ax.set_ylabel("Rata-rata Davies-Bouldin Index")
    ax.set_xticks(range(2, 11))

    fig.tight_layout()

    output_dir = prepare_figure_directory(output_dir)

    filename = (
        f"davies_bouldin_{feature_set}_{preprocessing}.png"
    )

    fig.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight",
    )

    if show:
        plt.show()

    plt.close(fig)

    return summary


# =========================================================
# 4. PERBANDINGAN FEATURE SET
# =========================================================

def compare_feature_sets(
    df,
    preprocessing,
    n_clusters,
    output_dir=FIGURES_DIR,
    show=True,
):
    """
    Membandingkan FS1-FS4 pada preprocessing dan K yang sama.

    Nilai metrik merupakan rata-rata dari 10 random state.
    """

    subset = df[
        (df["preprocessing"] == preprocessing)
        & (df["n_clusters"] == n_clusters)
    ]

    if subset.empty:
        raise ValueError("Data perbandingan Feature Set tidak tersedia.")

    summary = (
        subset.groupby("feature_set")
        .agg(
            inertia_mean=("inertia", "mean"),
            silhouette_mean=("silhouette_score", "mean"),
            dbi_mean=("davies_bouldin_index", "mean"),
        )
        .reset_index()
    )

    summary = summary.sort_values("feature_set")

    metrics = [
        ("inertia_mean", "Rata-rata Inertia", "Inertia"),
        (
            "silhouette_mean",
            "Rata-rata Silhouette Score",
            "Silhouette Score",
        ),
        ("dbi_mean", "Rata-rata DBI", "Davies-Bouldin Index"),
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(17, 5),
    )

    for ax, (column, ylabel, title) in zip(axes, metrics):
        sns.barplot(
            data=summary,
            x="feature_set",
            y=column,
            ax=ax,
        )

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Feature Set")
        ax.set_ylabel(ylabel)

    fig.suptitle(
        f"Perbandingan Feature Set - {preprocessing} - K={n_clusters}",
        fontsize=14,
        fontweight="bold",
    )

    fig.tight_layout()

    output_dir = prepare_figure_directory(output_dir)

    filename = (
        f"comparison_feature_sets_{preprocessing}_K{n_clusters}.png"
    )

    fig.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight",
    )

    if show:
        plt.show()

    plt.close(fig)

    return summary


# =========================================================
# 5. PERBANDINGAN PREPROCESSING
# =========================================================

def compare_preprocessing(
    df,
    feature_set,
    n_clusters,
    output_dir=FIGURES_DIR,
    show=True,
):
    """
    Membandingkan P1-P3 pada Feature Set dan K yang sama.

    Nilai metrik merupakan rata-rata dari 10 random state.
    """

    subset = df[
        (df["feature_set"] == feature_set)
        & (df["n_clusters"] == n_clusters)
    ]

    if subset.empty:
        raise ValueError("Data perbandingan preprocessing tidak tersedia.")

    summary = (
        subset.groupby("preprocessing")
        .agg(
            inertia_mean=("inertia", "mean"),
            silhouette_mean=("silhouette_score", "mean"),
            dbi_mean=("davies_bouldin_index", "mean"),
        )
        .reset_index()
    )

    summary = summary.sort_values("preprocessing")

    metrics = [
        ("inertia_mean", "Rata-rata Inertia", "Inertia"),
        (
            "silhouette_mean",
            "Rata-rata Silhouette Score",
            "Silhouette Score",
        ),
        ("dbi_mean", "Rata-rata DBI", "Davies-Bouldin Index"),
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(17, 5),
    )

    for ax, (column, ylabel, title) in zip(axes, metrics):
        sns.barplot(
            data=summary,
            x="preprocessing",
            y=column,
            ax=ax,
        )

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Skenario Preprocessing")
        ax.set_ylabel(ylabel)

    fig.suptitle(
        f"Perbandingan Preprocessing - {feature_set} - K={n_clusters}",
        fontsize=14,
        fontweight="bold",
    )

    fig.tight_layout()

    output_dir = prepare_figure_directory(output_dir)

    filename = (
        f"comparison_preprocessing_{feature_set}_K{n_clusters}.png"
    )

    fig.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight",
    )

    if show:
        plt.show()

    plt.close(fig)

    return summary



# =========================================================
# 6. DISTRIBUSI CLUSTER
# =========================================================

def plot_cluster_distribution(
    cluster_sizes,
    feature_set,
    preprocessing,
    n_clusters,
    random_state,
    output_dir=FIGURES_DIR,
    show=True,
):
    """
    Membuat grafik distribusi jumlah dan persentase nasabah
    pada setiap cluster.

    cluster_sizes dapat berupa dictionary hasil
    get_cluster_sizes() atau string JSON dari CSV.
    """

    import json

    if isinstance(cluster_sizes, str):
        try:
            cluster_sizes = json.loads(cluster_sizes)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "Format data distribusi cluster tidak valid."
            ) from exc

    if not isinstance(cluster_sizes, dict) or not cluster_sizes:
        raise ValueError("Data distribusi cluster tidak valid.")

    # Validasi jumlah anggota cluster.
    normalized_sizes = {}

    for key, value in cluster_sizes.items():
        try:
            cluster_id = int(key)
            size = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "ID cluster dan jumlah anggota harus berupa bilangan bulat."
            ) from exc

        if size < 0:
            raise ValueError(
                "Jumlah anggota cluster tidak boleh negatif."
            )

        normalized_sizes[cluster_id] = size

    if len(normalized_sizes) != len(cluster_sizes):
        raise ValueError("Terdapat ID cluster yang duplikat.")

    total_customers = sum(normalized_sizes.values())

    if total_customers <= 0:
        raise ValueError("Total anggota cluster harus lebih dari nol.")

    # Menyusun data distribusi.
    distribution = pd.DataFrame({
        "cluster": [
            f"Cluster {key}"
            for key in sorted(normalized_sizes)
        ],
        "jumlah_nasabah": [
            normalized_sizes[key]
            for key in sorted(normalized_sizes)
        ],
    })

    distribution["persentase"] = (
        distribution["jumlah_nasabah"]
        / total_customers
        * 100
    )

    # Membuat grafik.
    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        distribution["cluster"],
        distribution["jumlah_nasabah"],
    )

    # Menampilkan jumlah dan persentase di atas batang.
    for bar, count, percentage in zip(
        bars,
        distribution["jumlah_nasabah"],
        distribution["persentase"],
    ):
        ax.annotate(
            f"{count:,}\n({percentage:.2f}%)",
            xy=(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
            ),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_title(
        (
            f"Distribusi Cluster - {feature_set} - "
            f"{preprocessing} - K={n_clusters} - "
            f"Seed={random_state}"
        ),
        fontsize=12,
        fontweight="bold",
    )

    ax.set_xlabel("Cluster")
    ax.set_ylabel("Jumlah Nasabah")
    ax.set_ylim(
        0,
        distribution["jumlah_nasabah"].max() * 1.18,
    )

    fig.tight_layout()

    output_dir = prepare_figure_directory(output_dir)

    filename = (
        f"distribution_{feature_set}_{preprocessing}_"
        f"K{n_clusters}_seed{random_state}.png"
    )

    fig.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight",
    )

    if show:
        plt.show()

    plt.close(fig)

    return distribution


# =========================================================
# 7. HEATMAP PROFIL CLUSTER
# =========================================================

def plot_cluster_profile_heatmap(
    mean_profile,
    feature_set,
    preprocessing,
    n_clusters,
    output_dir=FIGURES_DIR,
    show=True,
):
    """
    Membuat heatmap karakteristik rata-rata nasabah
    berdasarkan cluster.

    Setiap fitur distandardisasi secara terpisah hanya
    untuk keperluan visualisasi agar perbedaan skala
    antarvariabel tidak mendominasi heatmap.

    Data profil asli tidak diubah.
    """

    if not isinstance(mean_profile, pd.DataFrame):
        raise TypeError(
            "mean_profile harus berupa pandas DataFrame."
        )

    if mean_profile.empty:
        raise ValueError("Data profil cluster kosong.")

    if mean_profile.isnull().any().any():
        raise ValueError(
            "Data profil cluster mengandung missing values."
        )

    numeric_profile = mean_profile.select_dtypes(
        include=np.number
    )

    if numeric_profile.empty:
        raise ValueError(
            "Tidak ditemukan fitur numerik untuk heatmap."
        )

    if not np.isfinite(
        numeric_profile.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Data profil mengandung nilai tidak valid."
        )

    # Standardisasi per fitur berdasarkan nilai antarcluster.
    # Standardisasi ini hanya untuk visualisasi.
    profile_std = numeric_profile.std(axis=0, ddof=0)

    profile_std = profile_std.replace(0, np.nan)

    standardized_profile = (
        numeric_profile - numeric_profile.mean(axis=0)
    ) / profile_std

    # Fitur konstan diberi nilai 0 karena tidak memiliki
    # variasi antarcluster.
    standardized_profile = standardized_profile.fillna(0)

    fig, ax = plt.subplots(
        figsize=(
            max(10, len(numeric_profile.columns) * 1.1),
            max(4, len(numeric_profile.index) * 1.0),
        )
    )

    sns.heatmap(
        standardized_profile,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0,
        linewidths=0.5,
        ax=ax,
        cbar_kws={
            "label": "Skor Standar Antarcluster"
        },
    )

    ax.set_title(
        (
            f"Heatmap Profil Cluster - {feature_set} - "
            f"{preprocessing} - K={n_clusters}"
        ),
        fontsize=13,
        fontweight="bold",
    )

    ax.set_xlabel("Karakteristik Nasabah")
    ax.set_ylabel("Cluster")

    fig.tight_layout()

    output_dir = prepare_figure_directory(output_dir)

    filename = (
        f"profile_heatmap_{feature_set}_{preprocessing}_"
        f"K{n_clusters}.png"
    )

    fig.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight",
    )

    if show:
        plt.show()

    plt.close(fig)

    return standardized_profile
