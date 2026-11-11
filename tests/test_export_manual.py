import sys
from pathlib import Path

import pandas as pd

# Menambahkan direktori utama proyek ke Python path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import (
    load_dataset,
    prepare_dataset,
)

from src.feature_selection import select_features
from src.scaling import preprocess_features
from src.clustering import run_kmeans

from src.cluster_profiling import create_clustered_dataset

from src.export import (
    create_excel_export,
    save_excel_export,
    save_csv_export,
    dataframe_to_csv_bytes,
)


# 1. Memuat dan menyiapkan dataset.
df = prepare_dataset(load_dataset())

# 2. Menentukan konfigurasi clustering.
feature_set = "FS4"
preprocessing = "P1"
n_clusters = 3
random_state = 0

# 3. Melakukan pemilihan fitur.
X = select_features(df, feature_set)

# 4. Melakukan preprocessing dan scaling.
X_processed, scaler = preprocess_features(
    X,
    preprocessing,
)

# 5. Menjalankan K-Means.
model, labels = run_kmeans(
    X_processed,
    n_clusters,
    random_state,
)

# 6. Membuat dataset dengan label cluster.
clustered_df = create_clustered_dataset(
    df,
    labels,
)

# 7. Memuat seluruh hasil 1.080 eksperimen.
experiment_results_df = pd.read_csv(
    "results/experiments/experiment_results.csv"
)

# 8. Menyiapkan informasi konfigurasi.
configuration = {
    "Feature Set": feature_set,
    "Preprocessing": preprocessing,
    "Jumlah Cluster": n_clusters,
    "Random State": random_state,
    "Init": "k-means++",
    "N Init": 20,
    "Max Iter": 300,
    "Tolerance": 0.0001,
    "Algorithm": "lloyd",
    "Jumlah Nasabah": len(df),
    "Jumlah Fitur": X.shape[1],
}

# 9. Membuat laporan Excel.
excel_bytes = create_excel_export(
    clustered_df,
    experiment_results_df,
    configuration,
)

# 10. Menyimpan laporan Excel.
excel_path = save_excel_export(
    excel_bytes,
    "laporan_hasil_clustering.xlsx",
)

# 11. Menyimpan dataset hasil clustering ke CSV.
csv_path = save_csv_export(
    clustered_df,
    "data_hasil_clustering.csv",
)

# 12. Menguji konversi CSV ke bytes.
csv_bytes = dataframe_to_csv_bytes(
    experiment_results_df
)

print("\nPENGUJIAN MODUL EXPORT BERHASIL")
print("Jumlah data clustering :", len(clustered_df))
print("Jumlah hasil eksperimen:", len(experiment_results_df))
print("Ukuran Excel           :", len(excel_bytes), "bytes")
print("Ukuran CSV             :", len(csv_bytes), "bytes")
print("File Excel             :", excel_path)
print("File CSV               :", csv_path)

# 13. Memeriksa isi lembar Excel.
excel_file = pd.ExcelFile(excel_path)

print("\nLEMBAR EXCEL:")
print(excel_file.sheet_names)

# 14. Memeriksa jumlah baris pada beberapa lembar.
print("\nPEMERIKSAAN DATA EXCEL:")
print(
    "Data Clustering:",
    len(pd.read_excel(excel_path, sheet_name="Data Clustering")),
)
print(
    "Distribusi Cluster:",
    len(pd.read_excel(excel_path, sheet_name="Distribusi Cluster")),
)
print(
    "Evaluasi Eksperimen:",
    len(pd.read_excel(excel_path, sheet_name="Evaluasi Eksperimen")),
)