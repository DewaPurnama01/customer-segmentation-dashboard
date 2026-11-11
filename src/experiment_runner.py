
"""
Modul untuk menjalankan eksperimen K-Means secara sistematis.

Rancangan eksperimen:
- Feature Set : FS1, FS2, FS3, FS4
- Preprocessing: P1, P2, P3
- Jumlah cluster: K = 2 sampai 10
- Random state: 0 sampai 9

Total: 4 x 3 x 9 x 10 = 1.080 eksperimen.

Seluruh metrik evaluasi dihitung menggunakan data lengkap.
"""

import json
import time
from pathlib import Path

import pandas as pd

from src.feature_selection import select_features
from src.scaling import (
    get_preprocessing_scenarios,
    preprocess_features,
)
from src.clustering import (
    run_kmeans,
    get_cluster_sizes,
)
from src.evaluation import evaluate_clustering


# =========================================================
# KONFIGURASI EKSPERIMEN
# =========================================================

FEATURE_SET_CODES = ["FS1", "FS2", "FS3", "FS4"]
PREPROCESSING_CODES = ["P1", "P2", "P3"]
K_VALUES = list(range(2, 11))
RANDOM_STATES = list(range(10))

TOTAL_EXPERIMENTS = (
    len(FEATURE_SET_CODES)
    * len(PREPROCESSING_CODES)
    * len(K_VALUES)
    * len(RANDOM_STATES)
)

DEFAULT_OUTPUT_DIR = Path("results/experiments")


# =========================================================
# MENJALANKAN SATU EKSPERIMEN
# =========================================================

def run_single_experiment(
    df,
    feature_set,
    preprocessing,
    n_clusters,
    random_state,
):
    """
    Menjalankan satu konfigurasi eksperimen K-Means.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataset asli yang sudah divalidasi.
    feature_set : str
        Kode Feature Set FS1 sampai FS4.
    preprocessing : str
        Kode preprocessing P1 sampai P3.
    n_clusters : int
        Jumlah cluster.
    random_state : int
        Nilai random state.

    Returns
    -------
    dict
        Hasil konfigurasi, evaluasi, distribusi cluster,
        dan durasi eksperimen.
    """

    start_time = time.perf_counter()

    # 1. Memilih fitur.
    selected_features = select_features(
        df,
        feature_set,
    )

    # 2. Melakukan preprocessing dan scaling.
    processed_features, scaler = preprocess_features(
        selected_features,
        preprocessing,
    )

    # 3. Menjalankan K-Means.
    model, labels = run_kmeans(
        processed_features,
        n_clusters=n_clusters,
        random_state=random_state,
    )

    # 4. Menghitung metrik evaluasi menggunakan seluruh data.
    metrics = evaluate_clustering(
        processed_features,
        labels,
        model=model,
    )

    # 5. Menghitung distribusi anggota cluster.
    cluster_sizes = get_cluster_sizes(labels)

    duration = time.perf_counter() - start_time

    # 6. Menggabungkan seluruh hasil.
    result = {
        "feature_set": feature_set,
        "preprocessing": preprocessing,
        "n_clusters": n_clusters,
        "random_state": random_state,
        "cluster_sizes": json.dumps(
            cluster_sizes,
            sort_keys=True,
        ),
        "n_iterations": model.n_iter_,
        "duration_seconds": round(duration, 4),
    }

    # Menambahkan hasil Inertia, Silhouette, dan DBI.
    result.update(metrics)

    return result


# =========================================================
# MENJALANKAN SELURUH EKSPERIMEN
# =========================================================

def run_all_experiments(
    df,
    output_dir=DEFAULT_OUTPUT_DIR,
    save_interval=10,
):
    """
    Menjalankan seluruh 1.080 kombinasi eksperimen.

    Hasil disimpan secara berkala agar hasil eksperimen
    yang sudah selesai tidak hilang jika proses terhenti.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataset asli yang sudah divalidasi.
    output_dir : str atau Path
        Folder penyimpanan hasil eksperimen.
    save_interval : int
        Penyimpanan sementara setiap sejumlah eksperimen.

    Returns
    -------
    pandas.DataFrame
        Tabel seluruh hasil eksperimen.
    """

    if df is None or df.empty:
        raise ValueError("Dataset kosong atau tidak tersedia.")

    if save_interval < 1:
        raise ValueError("save_interval minimal bernilai 1.")

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = output_dir / "experiment_results.csv"
    temporary_file = output_dir / "experiment_results_progress.csv"

    scenarios = get_preprocessing_scenarios()

    # Memastikan seluruh skenario yang diperlukan tersedia.
    for preprocessing in PREPROCESSING_CODES:
        if preprocessing not in scenarios:
            raise ValueError(
                f"Skenario {preprocessing} tidak tersedia."
            )

    results = []

    # Cache hasil preprocessing agar tidak dihitung berulang.
    preprocessing_cache = {}

    print("=" * 65)
    print("MEMULAI EKSPERIMEN K-MEANS")
    print("=" * 65)
    print(f"Jumlah dataset       : {len(df)}")
    print(f"Feature Set          : {len(FEATURE_SET_CODES)}")
    print(f"Preprocessing        : {len(PREPROCESSING_CODES)}")
    print(f"Nilai K              : {len(K_VALUES)}")
    print(f"Random State         : {len(RANDOM_STATES)}")
    print(f"Total eksperimen     : {TOTAL_EXPERIMENTS}")
    print("=" * 65)

    overall_start = time.perf_counter()
    experiment_number = 0

    try:
        for feature_set in FEATURE_SET_CODES:

            # Pemilihan fitur dilakukan satu kali per Feature Set.
            selected_features = select_features(
                df,
                feature_set,
            )

            for preprocessing in PREPROCESSING_CODES:

                # Preprocessing dilakukan satu kali per kombinasi
                # Feature Set dan skenario preprocessing.
                cache_key = (feature_set, preprocessing)

                if cache_key not in preprocessing_cache:
                    processed_features, scaler = preprocess_features(
                        selected_features,
                        preprocessing,
                    )

                    preprocessing_cache[cache_key] = processed_features

                X = preprocessing_cache[cache_key]

                for n_clusters in K_VALUES:

                    for random_state in RANDOM_STATES:

                        experiment_number += 1
                        experiment_start = time.perf_counter()

                        # Menjalankan K-Means.
                        model, labels = run_kmeans(
                            X,
                            n_clusters=n_clusters,
                            random_state=random_state,
                        )

                        # Evaluasi menggunakan seluruh data.
                        metrics = evaluate_clustering(
                            X,
                            labels,
                            model=model,
                        )

                        # Distribusi anggota cluster.
                        cluster_sizes = get_cluster_sizes(labels)

                        experiment_duration = (
                            time.perf_counter() - experiment_start
                        )

                        result = {
                            "experiment_id": experiment_number,
                            "feature_set": feature_set,
                            "preprocessing": preprocessing,
                            "n_clusters": n_clusters,
                            "random_state": random_state,
                            "cluster_sizes": json.dumps(
                                cluster_sizes,
                                sort_keys=True,
                            ),
                            "n_iterations": model.n_iter_,
                            "duration_seconds": round(
                                experiment_duration,
                                4,
                            ),
                        }

                        result.update(metrics)
                        results.append(result)

                        print(
                            f"[{experiment_number}/{TOTAL_EXPERIMENTS}] "
                            f"{feature_set} | {preprocessing} | "
                            f"K={n_clusters} | Seed={random_state} | "
                            f"{experiment_duration:.2f} detik"
                        )

                        # Simpan hasil sementara secara berkala.
                        if experiment_number % save_interval == 0:
                            pd.DataFrame(results).to_csv(
                                temporary_file,
                                index=False,
                            )

    except KeyboardInterrupt:
        print("\nProses dihentikan oleh pengguna.")

        if results:
            pd.DataFrame(results).to_csv(
                temporary_file,
                index=False,
            )
            print(f"Hasil sementara tersimpan: {temporary_file}")

        raise

    # Menghitung durasi total.
    total_duration = time.perf_counter() - overall_start

    results_df = pd.DataFrame(results)

    # Menyimpan hasil akhir.
    results_df.to_csv(
        output_file,
        index=False,
    )

    # Menghapus file sementara jika proses selesai.
    if temporary_file.exists():
        temporary_file.unlink()

    print("\n" + "=" * 65)
    print("SELURUH EKSPERIMEN SELESAI")
    print("=" * 65)
    print(f"Eksperimen berhasil : {len(results_df)}")
    print(f"Total durasi        : {total_duration:.2f} detik")
    print(f"Durasi (menit)      : {total_duration / 60:.2f} menit")
    print(f"File hasil          : {output_file}")
    print("=" * 65)

    return results_df
