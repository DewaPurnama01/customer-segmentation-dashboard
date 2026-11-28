import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler

FIN = ['Income', 'CCAvg', 'Mortgage']
BIN = ['Securities Account', 'CD Account', 'Online', 'CreditCard']
FEATURES = {
    'FS1': FIN.copy(),
    'FS2': ['Age', 'Family'] + FIN,
    'FS3': FIN + BIN,
    'FS4': ['Age', 'Family'] + FIN + BIN,
}
PREPROCESSING = {
    'P1': 'StandardScaler pada fitur numerik; biner tetap 0/1',
    'P2': 'RobustScaler pada fitur numerik; biner tetap 0/1',
    'P3': 'log1p fitur finansial lalu StandardScaler numerik; biner tetap 0/1',
}


def _input(df, fs, pp):
    if fs not in FEATURES or pp not in PREPROCESSING:
        raise ValueError('Gunakan FS1–FS4 dan P1–P3.')
    if not isinstance(df, pd.DataFrame):
        raise TypeError('Input wajib pandas.DataFrame.')
    if df.empty or not df.columns.is_unique:
        raise ValueError('Data kosong atau nama kolom duplikat.')
    cols = FEATURES[fs]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f'Kolom wajib tidak tersedia: {missing}')
    x = df[cols].copy()
    if not all(pd.api.types.is_numeric_dtype(x[c]) for c in cols):
        raise ValueError('Fitur harus bertipe numerik, bukan teks.')
    if x.isna().any().any() or not np.isfinite(x.to_numpy(dtype=float)).all():
        raise ValueError('Fitur mengandung missing value atau nilai tidak finite.')
    if (x[FIN] < 0).any().any():
        raise ValueError('Fitur finansial tidak boleh negatif.')
    for c in cols:
        if c in BIN and not x[c].isin([0, 1]).all():
            raise ValueError(f'{c} wajib 0/1.')
    # Urutan operasi dipertahankan sesuai implementasi eksperimen.
    if pp == 'P3':
        x[FIN] = np.log1p(x[FIN])
    return x.astype(float), [c for c in cols if c not in BIN]


def prepare(df, fs='FS1', pp='P1'):
    """Fit preprocessing. Mengembalikan (X DataFrame, scaler). Index serta urutan baris tetap; ID tidak dimasukkan sebagai fitur. Scaler hanya di-fit pada kolom numerik dari FS yang dipilih."""
    x, nums = _input(df, fs, pp)
    scaler = RobustScaler() if pp == 'P2' else StandardScaler()
    x[nums] = scaler.fit_transform(x[nums])
    return x, scaler


def transform_data(df, scaler, fs='FS1', pp='P1'):
    """Transform dengan scaler tersimpan tanpa fit ulang. fs dan pp wajib sama dengan saat prepare(); P3 otomatis menerapkan log1p. Simpan fs/pp bersama scaler agar konfigurasi tidak tertukar."""
    x, nums = _input(df, fs, pp)
    expected_type = RobustScaler if pp == 'P2' else StandardScaler
    if not isinstance(scaler, expected_type):
        raise ValueError('Tipe scaler tidak sesuai dengan preprocessing.')
    if not hasattr(scaler, 'feature_names_in_'):
        raise ValueError('Gunakan scaler yang dihasilkan prepare().')
    if list(scaler.feature_names_in_) != nums:
        raise ValueError('Kolom scaler tidak sesuai dengan feature set.')
    x[nums] = scaler.transform(x[nums])
    return x
