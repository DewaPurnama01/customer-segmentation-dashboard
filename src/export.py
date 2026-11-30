"""
Modul ekspor hasil analisis clustering.

Fitur:
- Mengekspor dataset nasabah beserta label cluster.
- Mengekspor distribusi anggota cluster.
- Mengekspor profil rata-rata dan median setiap cluster.
- Mengekspor hasil evaluasi eksperimen.
- Mengekspor konfigurasi eksperimen.
- Membuat laporan lengkap dalam format Excel.
- Menyimpan hasil ekspor ke direktori lokal.
"""

import json
from io import BytesIO
from pathlib import Path

import pandas as pd

from src.cluster_profiling import (
    get_cluster_distribution,
    get_cluster_profile,
)


# Direktori default penyimpanan hasil ekspor.
EXPORT_DIR = Path("results/exports")


def _validate_dataframe(df, name):
    """
    Memastikan input merupakan DataFrame yang tidak kosong.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"{name} harus berupa pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            f"{name} tidak boleh kosong."
        )


def _configuration_to_dataframe(configuration):
    """
    Mengubah konfigurasi eksperimen menjadi DataFrame
    agar dapat dimasukkan ke lembar Excel.
    """
    if configuration is None:
        configuration = {}

    if not isinstance(configuration, dict):
        raise TypeError(
            "Konfigurasi eksperimen harus berupa dictionary."
        )

    rows = []

    for key, value in configuration.items():
        if isinstance(value, (dict, list, tuple)):
            value = json.dumps(
                value,
                ensure_ascii=False,
                default=str,
            )

        rows.append({
            "Parameter": str(key),
            "Nilai": str(value),
        })

    if not rows:
        rows.append({
            "Parameter": "Informasi",
            "Nilai": "Konfigurasi tidak disertakan.",
        })

    return pd.DataFrame(rows)


def dataframe_to_csv_bytes(df):
    """
    Mengubah DataFrame menjadi file CSV dalam bentuk bytes.

    Format UTF-8 dengan BOM digunakan agar karakter
    dapat dibaca dengan baik oleh Microsoft Excel.
    """
    _validate_dataframe(df, "Data")

    return df.to_csv(
        index=False
    ).encode("utf-8-sig")


def create_excel_export(
    clustered_df,
    experiment_results_df,
    configuration=None,
    comparison_results_df=None,
):
    """
    Membuat laporan lengkap hasil clustering dalam format Excel.

    Parameters
    ----------
    clustered_df : pandas.DataFrame
        Dataset asli yang sudah dilengkapi kolom Cluster.
    experiment_results_df : pandas.DataFrame
        Hasil eksperimen K-Means.
    configuration : dict, optional
        Informasi konfigurasi eksperimen.

    Returns
    -------
    bytes
        File Excel dalam bentuk bytes.
    """
    _validate_dataframe(
        clustered_df,
        "Dataset hasil clustering",
    )

    _validate_dataframe(
        experiment_results_df,
        "Hasil eksperimen",
    )

    if "Cluster" not in clustered_df.columns:
        raise ValueError(
            "Dataset harus memiliki kolom 'Cluster'."
        )

    # Membuat distribusi dan profil cluster dari data asli.
    distribution_df = get_cluster_distribution(
        clustered_df
    ).reset_index()

    profiles = get_cluster_profile(
        clustered_df
    )

    mean_profile_df = profiles["mean"].reset_index()
    median_profile_df = profiles["median"].reset_index()

    # Menyiapkan informasi konfigurasi.
    configuration_df = _configuration_to_dataframe(
        configuration
    )

    # Membuat file Excel di memori.
    output = BytesIO()

    with pd.ExcelWriter(
        output,
        engine="openpyxl",
    ) as writer:

        clustered_df.to_excel(
            writer,
            sheet_name="Data Clustering",
            index=False,
        )

        distribution_df.to_excel(
            writer,
            sheet_name="Distribusi Cluster",
            index=False,
        )

        mean_profile_df.to_excel(
            writer,
            sheet_name="Profil Rata-rata",
            index=False,
        )

        median_profile_df.to_excel(
            writer,
            sheet_name="Profil Median",
            index=False,
        )

        experiment_results_df.to_excel(
            writer,
            sheet_name="Evaluasi Eksperimen",
            index=False,
        )

        configuration_df.to_excel(
            writer,
            sheet_name="Konfigurasi",
            index=False,
        )

        if comparison_results_df is not None:
            if not isinstance(comparison_results_df, pd.DataFrame):
                raise TypeError("Hasil perbandingan harus berupa pandas DataFrame.")
            if not comparison_results_df.empty:
                comparison_results_df.to_excel(
                    writer,
                    sheet_name="Perbandingan Model",
                    index=False,
                )

    output.seek(0)

    return output.getvalue()


def save_excel_export(
    file_bytes,
    filename="laporan_hasil_clustering.xlsx",
    output_dir=EXPORT_DIR,
):
    """
    Menyimpan file Excel ke direktori lokal.

    Returns
    -------
    pathlib.Path
        Lokasi file yang berhasil disimpan.
    """
    if not isinstance(file_bytes, bytes):
        raise TypeError(
            "file_bytes harus berupa bytes."
        )

    if not file_bytes:
        raise ValueError(
            "File yang akan disimpan kosong."
        )

    output_path = Path(output_dir)
    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    file_path = output_path / filename

    file_path.write_bytes(file_bytes)

    return file_path


def save_csv_export(
    df,
    filename,
    output_dir=EXPORT_DIR,
):
    """
    Menyimpan DataFrame sebagai file CSV.

    Returns
    -------
    pathlib.Path
        Lokasi file CSV yang berhasil disimpan.
    """
    csv_bytes = dataframe_to_csv_bytes(df)

    output_path = Path(output_dir)
    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    file_path = output_path / filename

    file_path.write_bytes(csv_bytes)

    return file_path