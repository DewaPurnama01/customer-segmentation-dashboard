"""Perbandingan K-Means dan K-Medoids pada FS1/P2/K=3."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import kmedoids
import numpy as np
import pandas as pd

from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    pairwise_distances,
    silhouette_score,
)
from threadpoolctl import threadpool_limits

from src.clustering import get_cluster_sizes, run_kmeans
from src.feature_selection import select_features
from src.scaling import preprocess_features


def run_comparison(df, output_dir="results/perbandingan"):
    """Menjalankan sepuluh seed untuk setiap metode."""

    if df is None or df.empty:
        raise ValueError("Dataset kosong.")

    if "ID" not in df.columns or not df["ID"].is_unique:
        raise ValueError("Dataset harus memiliki kolom ID yang unik.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    selected_features = select_features(df, "FS1")
    X, scaler = preprocess_features(selected_features, "P2")

    results = []
    assignments = df[["ID"]].copy()
    labels_by_method = {
        "K-Means": [],
        "K-Medoids": [],
    }

    with threadpool_limits(limits=1):
        # Waktu pembuatan matriks jarak dicatat tersendiri.
        start = perf_counter()
        distances = pairwise_distances(X, metric="euclidean")
        np.fill_diagonal(distances, 0)
        distance_seconds = perf_counter() - start

        for seed in range(10):
            start = perf_counter()
            model, kmeans_labels = run_kmeans(
                X,
                n_clusters=3,
                random_state=seed,
            )
            kmeans_seconds = perf_counter() - start

            start = perf_counter()
            medoids_result = kmedoids.fasterpam(
                distances,
                medoids=3,
                max_iter=300,
                init="random",
                random_state=seed,
                n_cpu=1,
            )
            kmedoids_seconds = perf_counter() - start
            kmedoids_labels = np.asarray(medoids_result.labels)

            runs = [
                ("K-Means", kmeans_labels, kmeans_seconds),
                ("K-Medoids", kmedoids_labels, kmedoids_seconds),
            ]

            for method, labels, seconds in runs:
                if len(np.unique(labels)) != 3:
                    raise ValueError(
                        f"{method} pada seed {seed} tidak menghasilkan "
                        "tiga klaster."
                    )

                labels_by_method[method].append(labels.copy())

                column_name = f"{method}_seed_{seed}"
                assignments[column_name] = labels

                results.append({
                    "metode": method,
                    "feature_set": "FS1",
                    "preprocessing": "P2",
                    "n_clusters": 3,
                    "seed": seed,
                    "silhouette": silhouette_score(
                        distances,
                        labels,
                        metric="precomputed",
                    ),
                    "dbi": davies_bouldin_score(X, labels),
                    "waktu_clustering": seconds,
                    "cluster_sizes": json.dumps(
                        get_cluster_sizes(labels),
                        sort_keys=True,
                    ),
                })

            # Simpan progres setelah kedua metode selesai.
            pd.DataFrame(results).to_csv(
                output_dir / "perbandingan_20_fitting.csv",
                index=False,
            )

            print(f"Seed {seed} selesai", flush=True)

    results_df = pd.DataFrame(results)

    summary = results_df.groupby("metode").agg(
        jumlah_percobaan=("seed", "count"),
        silhouette_rata=("silhouette", "mean"),
        silhouette_std=("silhouette", "std"),
        dbi_rata=("dbi", "mean"),
        dbi_std=("dbi", "std"),
        waktu_rata=("waktu_clustering", "mean"),
    )

    # ARI membandingkan keanggotaan dari setiap pasangan seed.
    for method, labels_list in labels_by_method.items():
        ari_values = [
            adjusted_rand_score(labels_list[i], labels_list[j])
            for i in range(len(labels_list))
            for j in range(i + 1, len(labels_list))
        ]
        summary.loc[method, "ari_rata"] = np.mean(ari_values)
        summary.loc[method, "ari_min"] = np.min(ari_values)

    summary.to_csv(output_dir / "ringkasan_perbandingan.csv")
    assignments.to_csv(
        output_dir / "label_perbandingan.csv",
        index=False,
    )

    metadata = {
        "feature_set": "FS1",
        "features": list(X.columns),
        "preprocessing": "P2",
        "n_clusters": 3,
        "seeds": list(range(10)),
        "n_samples": len(df),
        "kmeans_initializations_per_seed": 20,
        "kmedoids_initializations_per_seed": 1,
        "kmedoids_algorithm": "FasterPAM",
        "distance_metric": "euclidean",
        "distance_matrix_seconds": distance_seconds,
        "timing_scope": (
            "Waktu clustering per metode. Preprocessing, matriks "
            "jarak, dan evaluasi berada di luar waktu clustering."
        ),
    }

    (output_dir / "metadata_perbandingan.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nRingkasan perbandingan:")
    print(summary.round(6).to_string())

    return results_df, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Perbandingan K-Means dan K-Medoids."
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Lokasi CSV dataset nasabah.",
    )
    args = parser.parse_args()

    dataset = pd.read_csv(args.data)
    dataset.columns = dataset.columns.str.strip()

    run_comparison(dataset)