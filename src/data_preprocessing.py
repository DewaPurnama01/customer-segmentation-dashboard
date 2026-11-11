
"""
Modul preprocessing untuk Customer Segmentation Dashboard.

Tahap yang ditangani:
1. Membaca dataset CSV.
2. Memvalidasi struktur dan isi dataset.
3. Membuat ringkasan kondisi dataset.

Catatan:
- Dataset asli tidak diubah.
- Tidak ada penghapusan outlier otomatis.
- Tidak ada imputasi atau penghapusan baris otomatis.
- Feature Selection FS1-FS4 dan scaling P1-P3
  akan ditambahkan pada tahapan implementasi berikutnya.
"""

from pathlib import Path
from typing import Any

import pandas as pd


# ============================================================
# 1. KONFIGURASI DATASET
# ============================================================

EXPECTED_COLUMNS = [
    "ID",
    "Age",
    "Experience",
    "Income",
    "ZIP Code",
    "Family",
    "CCAvg",
    "Education",
    "Mortgage",
    "Personal Loan",
    "Securities Account",
    "CD Account",
    "Online",
    "CreditCard",
]

NUMERIC_COLUMNS = [
    "ID",
    "Age",
    "Experience",
    "Income",
    "ZIP Code",
    "Family",
    "CCAvg",
    "Education",
    "Mortgage",
    "Personal Loan",
    "Securities Account",
    "CD Account",
    "Online",
    "CreditCard",
]

BINARY_COLUMNS = [
    "Personal Loan",
    "Securities Account",
    "CD Account",
    "Online",
    "CreditCard",
]

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "raw"
    / "Bank_Personal_Loan_Modelling.csv"
)


# ============================================================
# 2. MEMBACA DATASET
# ============================================================

def load_dataset(source: Any = None) -> pd.DataFrame:
    """
    Membaca dataset dari file CSV.

    Parameters
    ----------
    source:
        Path atau nama file CSV, atau objek file uploader
        dari Streamlit. Jika None, gunakan dataset bawaan.

    Returns
    -------
    pd.DataFrame
        Dataset yang berhasil dibaca.

    Raises
    ------
    FileNotFoundError
        Jika file dataset tidak ditemukan.
    ValueError
        Jika file kosong atau gagal dibaca sebagai CSV.
    """

    if source is None:
        source = DEFAULT_DATASET_PATH

    # Pastikan file uploader dapat dibaca kembali
    if hasattr(source, "seek"):
        source.seek(0)

    try:
        df = pd.read_csv(source)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {source}"
        ) from exc
    except pd.errors.EmptyDataError as exc:
        raise ValueError(
            "File CSV kosong atau tidak memiliki data."
        ) from exc
    except pd.errors.ParserError as exc:
        raise ValueError(
            "Format CSV tidak dapat dibaca. "
            "Periksa pemisah kolom dan struktur file."
        ) from exc
    except Exception as exc:
        raise ValueError(
            f"Gagal membaca dataset: {exc}"
        ) from exc

    if df.empty:
        raise ValueError("Dataset tidak memiliki baris data.")

    # Menghilangkan spasi yang tidak sengaja pada nama kolom.
    # Tidak mengubah nama kolom selain membuang spasi di tepinya.
    df.columns = df.columns.astype(str).str.strip()

    return df


# ============================================================
# 3. VALIDASI DATASET
# ============================================================

def validate_dataset(df: pd.DataFrame) -> dict:
    """
    Memeriksa struktur dan kualitas dataset.

    Pemeriksaan meliputi:
    - Dataset kosong.
    - Kolom wajib.
    - Nama kolom duplikat.
    - Missing value.
    - Nilai yang tidak dapat dikonversi menjadi numerik.
    - ID duplikat.
    - Baris duplikat.
    - Nilai pada kolom biner.

    Fungsi ini hanya memeriksa data dan tidak menghapus,
    mengimputasi, atau mengubah baris dataset.

    Returns
    -------
    dict
        Hasil validasi, daftar error, warning, dan informasi data.
    """

    errors = []
    warnings = []
    information = []

    if not isinstance(df, pd.DataFrame):
        return {
            "is_valid": False,
            "errors": ["Input harus berupa pandas DataFrame."],
            "warnings": [],
            "information": [],
            "summary": {},
        }

    if df.empty:
        return {
            "is_valid": False,
            "errors": ["Dataset tidak memiliki baris data."],
            "warnings": [],
            "information": [],
            "summary": {},
        }

    # --------------------------------------------------------
    # A. Pemeriksaan nama kolom
    # --------------------------------------------------------

    duplicated_columns = (
        df.columns[df.columns.duplicated()].tolist()
    )

    if duplicated_columns:
        errors.append(
            "Terdapat nama kolom duplikat: "
            + ", ".join(map(str, duplicated_columns))
        )

    missing_columns = [
        column
        for column in EXPECTED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        errors.append(
            "Kolom wajib tidak ditemukan: "
            + ", ".join(missing_columns)
        )

    extra_columns = [
        column
        for column in df.columns
        if column not in EXPECTED_COLUMNS
    ]

    if extra_columns:
        warnings.append(
            "Terdapat kolom tambahan yang tidak termasuk "
            "struktur dataset acuan: "
            + ", ".join(map(str, extra_columns))
        )

    # Jika kolom wajib belum lengkap, pemeriksaan berikutnya
    # hanya dilakukan pada kolom yang tersedia.
    available_columns = [
        column
        for column in EXPECTED_COLUMNS
        if column in df.columns
    ]

    # --------------------------------------------------------
    # B. Pemeriksaan missing value
    # --------------------------------------------------------

    missing_counts = (
        df[available_columns]
        .isnull()
        .sum()
        .to_dict()
    )

    columns_with_missing = {
        column: int(count)
        for column, count in missing_counts.items()
        if count > 0
    }

    if columns_with_missing:
        detail = ", ".join(
            f"{column}: {count}"
            for column, count in columns_with_missing.items()
        )

        errors.append(
            "Ditemukan missing value pada kolom wajib: "
            + detail
            + ". Dataset perlu ditinjau sebelum clustering."
        )

    # --------------------------------------------------------
    # C. Pemeriksaan tipe data numerik
    # --------------------------------------------------------

    available_numeric = [
        column
        for column in NUMERIC_COLUMNS
        if column in df.columns
    ]

    invalid_numeric = {}

    for column in available_numeric:
        converted = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        invalid_count = int(
            (df[column].notna() & converted.isna()).sum()
        )

        if invalid_count > 0:
            invalid_numeric[column] = invalid_count

    if invalid_numeric:
        detail = ", ".join(
            f"{column}: {count}"
            for column, count in invalid_numeric.items()
        )

        errors.append(
            "Terdapat nilai nonnumerik pada kolom yang "
            "seharusnya numerik: " + detail
        )

    # --------------------------------------------------------
    # D. Pemeriksaan ID
    # --------------------------------------------------------

    if "ID" in df.columns:
        if df["ID"].isna().any():
            errors.append("Kolom ID memiliki nilai kosong.")

        duplicate_id_count = int(
            df["ID"].duplicated().sum()
        )

        if duplicate_id_count > 0:
            errors.append(
                f"Ditemukan {duplicate_id_count} ID duplikat."
            )

    # --------------------------------------------------------
    # E. Pemeriksaan baris duplikat
    # --------------------------------------------------------

    duplicate_row_count = int(
        df.duplicated().sum()
    )

    if duplicate_row_count > 0:
        warnings.append(
            f"Ditemukan {duplicate_row_count} baris duplikat. "
            "Baris tidak dihapus secara otomatis."
        )

    # --------------------------------------------------------
    # F. Pemeriksaan kolom biner
    # --------------------------------------------------------

    for column in BINARY_COLUMNS:
        if column not in df.columns:
            continue

        numeric_values = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        unique_values = set(
            numeric_values.dropna().unique().tolist()
        )

        invalid_values = unique_values - {0, 1}

        if invalid_values:
            errors.append(
                f"Kolom {column} seharusnya berisi nilai 0 atau 1. "
                f"Ditemukan nilai: {sorted(invalid_values)}"
            )

    # --------------------------------------------------------
    # G. Pemeriksaan nilai Experience
    # --------------------------------------------------------

    if "Experience" in df.columns:
        experience = pd.to_numeric(
            df["Experience"],
            errors="coerce"
        )

        negative_experience = int(
            (experience < 0).sum()
        )

        if negative_experience > 0:
            warnings.append(
                f"Ditemukan {negative_experience} nilai "
                "Experience negatif. Nilai ini tidak dihapus "
                "otomatis dan perlu mengikuti keputusan "
                "preprocessing dalam rancangan penelitian."
            )

    # --------------------------------------------------------
    # H. Informasi nilai nol yang valid
    # --------------------------------------------------------

    for column in ["CCAvg", "Mortgage"]:
        if column in df.columns:
            numeric_values = pd.to_numeric(
                df[column],
                errors="coerce"
            )

            zero_count = int(
                (numeric_values == 0).sum()
            )

            information.append(
                f"{column} memiliki {zero_count} nilai nol. "
                "Nilai nol dipertahankan karena dapat "
                "merepresentasikan kondisi nasabah yang valid."
            )

    # --------------------------------------------------------
    # I. Ringkasan dataset
    # --------------------------------------------------------

    summary = {
        "total_rows": int(df.shape[0]),
        "total_columns": int(df.shape[1]),
        "expected_columns": len(EXPECTED_COLUMNS),
        "missing_values": int(
            df[available_columns].isnull().sum().sum()
        ),
        "duplicate_rows": duplicate_row_count,
        "duplicate_ids": (
            int(df["ID"].duplicated().sum())
            if "ID" in df.columns
            else None
        ),
        "columns": df.columns.tolist(),
    }

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "information": information,
        "summary": summary,
    }


# ============================================================
# 4. MENYIAPKAN SALINAN DATASET
# ============================================================

def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Menghasilkan salinan dataset setelah validasi berhasil.

    Fungsi ini tidak melakukan:
    - Penghapusan outlier.
    - Penghapusan baris duplikat.
    - Imputasi missing value.
    - Scaling.
    - Feature selection.

    Tujuannya adalah menyediakan salinan data yang aman
    untuk diproses oleh modul berikutnya.
    """

    validation = validate_dataset(df)

    if not validation["is_valid"]:
        error_message = "\n".join(
            validation["errors"]
        )

        raise ValueError(
            "Dataset belum lolos validasi:\n"
            + error_message
        )

    return df.copy(deep=True)


# ============================================================
# 5. RINGKASAN DATASET
# ============================================================

def get_dataset_summary(df: pd.DataFrame) -> dict:
    """
    Menghasilkan informasi umum dataset untuk ditampilkan
    pada halaman Data & EDA di Streamlit.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input harus berupa pandas DataFrame.")

    return {
        "total_rows": int(df.shape[0]),
        "total_columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
        "data_types": {
            column: str(dtype)
            for column, dtype in df.dtypes.items()
        },
        "missing_values": {
            column: int(count)
            for column, count in df.isnull().sum().items()
        },
        "duplicate_rows": int(df.duplicated().sum()),
        "descriptive_statistics": df.describe(
            include="all"
        ).to_dict(),
    }
