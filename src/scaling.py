
"""
Modul preprocessing dan scaling untuk eksperimen K-Means.

P1: Tanpa transformasi log + StandardScaler
P2: Tanpa transformasi log + RobustScaler
P3: Log1p pada Income, CCAvg, Mortgage + StandardScaler

Fitur biner dipertahankan dalam bentuk 0 dan 1.
"""

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, RobustScaler


# Fitur biner yang tidak ikut proses scaling.
BINARY_FEATURES = [
    "Securities Account",
    "CD Account",
    "Online",
    "CreditCard",
]

# Fitur yang mendapat transformasi log1p pada skenario P3.
LOG_FEATURES = [
    "Income",
    "CCAvg",
    "Mortgage",
]


def get_preprocessing_scenarios():
    """
    Mengembalikan daftar skenario preprocessing penelitian.
    """
    return {
        "P1": {
            "name": "StandardScaler",
            "transformation": "None",
            "scaler": "StandardScaler",
        },
        "P2": {
            "name": "RobustScaler",
            "transformation": "None",
            "scaler": "RobustScaler",
        },
        "P3": {
            "name": "Log1p + StandardScaler",
            "transformation": "Log1p",
            "scaler": "StandardScaler",
        },
    }


def preprocess_features(df, scenario):
    """
    Menerapkan transformasi dan scaling sesuai skenario.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame hasil pemilihan fitur (FS1, FS2, FS3, atau FS4).
    scenario : str
        Kode skenario preprocessing: P1, P2, atau P3.

    Returns
    -------
    tuple
        (DataFrame hasil preprocessing, objek scaler)
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input harus berupa pandas DataFrame.")

    if df.empty:
        raise ValueError("Data fitur kosong.")

    scenario = str(scenario).upper().strip()

    if scenario not in ("P1", "P2", "P3"):
        raise ValueError(
            f"Skenario '{scenario}' tidak dikenal. "
            "Gunakan P1, P2, atau P3."
        )

    if not all(
        pd.api.types.is_numeric_dtype(df[column])
        for column in df.columns
    ):
        raise ValueError("Seluruh fitur harus bertipe numerik.")

    if df.isnull().any().any():
        raise ValueError("Data fitur mengandung missing values.")

    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("Data fitur mengandung nilai tidak valid.")

    # Salinan agar data input tidak berubah.
    processed_df = df.copy(deep=True)

    # Menentukan fitur biner yang benar-benar ada pada feature set.
    binary_columns = [
        column for column in processed_df.columns
        if column in BINARY_FEATURES
    ]

    # Memastikan fitur biner hanya berisi 0 dan 1.
    for column in binary_columns:
        if not processed_df[column].isin([0, 1]).all():
            raise ValueError(
                f"Kolom biner '{column}' harus hanya berisi 0 dan 1."
            )

    # Menentukan fitur numerik yang akan di-scaling.
    scaling_columns = [
        column for column in processed_df.columns
        if column not in binary_columns
    ]

    # Nilai finansial negatif tidak valid pada seluruh skenario,
    # bukan hanya pada P3. Ini menyamakan validasi dengan notebook
    # preprocessing yang menjadi artefak kontribusi.
    financial_columns = [
        column for column in LOG_FEATURES
        if column in processed_df.columns
    ]
    for column in financial_columns:
        if (processed_df[column] < 0).any():
            raise ValueError(
                f"Kolom '{column}' memiliki nilai negatif. "
                "Nilai finansial harus >= 0."
            )

    # Transformasi log1p khusus skenario P3.
    if scenario == "P3":
        for column in financial_columns:
            processed_df[column] = np.log1p(processed_df[column])

    # Pilih scaler berdasarkan skenario.
    if scenario in ("P1", "P3"):
        scaler = StandardScaler()
    else:
        scaler = RobustScaler()

    # Scaling hanya diterapkan pada fitur non-biner.
    if scaling_columns:
        for column in scaling_columns:
            processed_df[column] = processed_df[column].astype(float)
        processed_df[scaling_columns] = scaler.fit_transform(
            processed_df[scaling_columns]
        )

    return processed_df, scaler


def transform_data(df, scaler, scenario):
    """Transform data baru menggunakan scaler yang sudah di-fit.

    Kolom, urutan fitur, validasi domain, dan transformasi harus sama
    dengan saat ``preprocess_features`` dipanggil. Fungsi ini tidak
    melakukan fit ulang sehingga tidak terjadi data leakage.

    Returns
    -------
    pandas.DataFrame
        Data hasil transformasi dengan index dan urutan kolom dipertahankan.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input harus berupa pandas DataFrame.")
    if df.empty:
        raise ValueError("Data fitur kosong.")
    if not df.columns.is_unique:
        raise ValueError("Nama kolom fitur tidak boleh duplikat.")

    scenario = str(scenario).upper().strip()
    if scenario not in ("P1", "P2", "P3"):
        raise ValueError("Gunakan skenario P1, P2, atau P3.")

    processed = df.copy(deep=True)
    if not all(pd.api.types.is_numeric_dtype(processed[c]) for c in processed.columns):
        raise ValueError("Seluruh fitur harus bertipe numerik.")
    values = processed.to_numpy(dtype=float)
    if processed.isnull().any().any() or not np.isfinite(values).all():
        raise ValueError("Data fitur mengandung missing value atau nilai tidak finite.")

    binary_columns = [c for c in processed.columns if c in BINARY_FEATURES]
    for column in binary_columns:
        if not processed[column].isin([0, 1]).all():
            raise ValueError(f"Kolom biner '{column}' harus hanya berisi 0 dan 1.")

    financial_columns = [c for c in LOG_FEATURES if c in processed.columns]
    for column in financial_columns:
        if (processed[column] < 0).any():
            raise ValueError(f"Kolom '{column}' memiliki nilai negatif. Nilai finansial harus >= 0.")

    if scenario == "P3":
        for column in financial_columns:
            processed[column] = np.log1p(processed[column])

    scaling_columns = [c for c in processed.columns if c not in binary_columns]
    expected_scaler = RobustScaler if scenario == "P2" else StandardScaler
    if not isinstance(scaler, expected_scaler):
        raise ValueError("Tipe scaler tidak sesuai dengan skenario preprocessing.")
    if not hasattr(scaler, "feature_names_in_"):
        raise ValueError("Scaler belum di-fit menggunakan DataFrame bernama kolom.")
    if list(scaler.feature_names_in_) != scaling_columns:
        raise ValueError("Urutan atau nama kolom scaler tidak sesuai dengan data.")

    if scaling_columns:
        for column in scaling_columns:
            processed[column] = processed[column].astype(float)
        processed[scaling_columns] = scaler.transform(processed[scaling_columns])
    return processed
