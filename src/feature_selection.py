
"""
Modul pemilihan fitur untuk eksperimen K-Means.

Feature set:
FS1: Core Financial
FS2: Financial + Demographic
FS3: Financial + Banking Engagement
FS4: Combined
"""

import re
import pandas as pd


# Definisi fitur sesuai rancangan penelitian TK 1.
FEATURE_SETS = {
    "FS1": {
        "name": "Core Financial",
        "features": [
            "Income",
            "CCAvg",
            "Mortgage",
        ],
    },
    "FS2": {
        "name": "Financial + Demographic",
        "features": [
            "Age",
            "Family",
            "Income",
            "CCAvg",
            "Mortgage",
        ],
    },
    "FS3": {
        "name": "Financial + Banking Engagement",
        "features": [
            "Income",
            "CCAvg",
            "Mortgage",
            "Securities Account",
            "CD Account",
            "Online",
            "CreditCard",
        ],
    },
    "FS4": {
        "name": "Combined",
        "features": [
            "Age",
            "Family",
            "Income",
            "CCAvg",
            "Mortgage",
            "Securities Account",
            "CD Account",
            "Online",
            "CreditCard",
        ],
    },
}


def normalize_column_name(column_name):
    """
    Menyamakan format nama kolom untuk pencocokan.

    Contoh:
    'SecuritiesAccount' dan 'Securities Account'
    akan dianggap sebagai nama yang sama.
    """
    return re.sub(r"[^a-z0-9]", "", str(column_name).lower())


def resolve_feature_columns(df, feature_names):
    """
    Mencocokkan nama fitur rancangan dengan nama kolom dataset.
    Pencocokan tetap mempertahankan nama kolom asli dataset.
    """
    column_lookup = {
        normalize_column_name(column): column
        for column in df.columns
    }

    resolved_columns = []
    missing_features = []

    for feature in feature_names:
        normalized_feature = normalize_column_name(feature)

        if normalized_feature in column_lookup:
            resolved_columns.append(
                column_lookup[normalized_feature]
            )
        else:
            missing_features.append(feature)

    if missing_features:
        raise ValueError(
            "Fitur berikut tidak ditemukan dalam dataset: "
            + ", ".join(missing_features)
        )

    return resolved_columns


def get_feature_sets():
    """
    Mengembalikan daftar konfigurasi feature set.
    """
    return {
        key: {
            "name": value["name"],
            "features": value["features"].copy(),
        }
        for key, value in FEATURE_SETS.items()
    }


def select_features(df, feature_set):
    """
    Memilih kolom fitur berdasarkan FS1, FS2, FS3, atau FS4.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataset yang sudah melalui validasi.
    feature_set : str
        Kode feature set: FS1, FS2, FS3, atau FS4.

    Returns
    -------
    pandas.DataFrame
        DataFrame yang hanya berisi fitur terpilih.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input harus berupa pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset kosong. Tidak dapat memilih fitur.")

    feature_set = str(feature_set).upper().strip()

    if feature_set not in FEATURE_SETS:
        raise ValueError(
            f"Feature set '{feature_set}' tidak dikenal. "
            "Gunakan FS1, FS2, FS3, atau FS4."
        )

    configured_features = FEATURE_SETS[feature_set]["features"]
    selected_columns = resolve_feature_columns(
        df,
        configured_features
    )

    selected_df = df[selected_columns].copy()

    # Pastikan seluruh fitur terpilih bersifat numerik.
    for column in selected_df.columns:
        if not pd.api.types.is_numeric_dtype(selected_df[column]):
            raise ValueError(
                f"Kolom '{column}' harus bertipe numerik."
            )

    return selected_df


def get_feature_set_information(feature_set):
    """
    Mengembalikan informasi nama dan fitur dari suatu konfigurasi.
    """
    feature_set = str(feature_set).upper().strip()

    if feature_set not in FEATURE_SETS:
        raise ValueError(
            f"Feature set '{feature_set}' tidak dikenal."
        )

    return {
        "code": feature_set,
        "name": FEATURE_SETS[feature_set]["name"],
        "features": FEATURE_SETS[feature_set]["features"].copy(),
        "total_features": len(
            FEATURE_SETS[feature_set]["features"]
        ),
    }
