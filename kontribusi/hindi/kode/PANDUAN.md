# Modul preprocessing dan feature selection

Output:
1. preprocessing.py. 
2. Notebook BAB III (di TK I tetap dipakai sebagai dokumentasi audit data dan EDA)

| FS | Fitur, sesuai urutan matriks |
|---|---|
| FS1 | Income, CCAvg, Mortgage |
| FS2 | Age, Family, Income, CCAvg, Mortgage |
| FS3 | Income, CCAvg, Mortgage, Securities Account, CD Account, Online, CreditCard |
| FS4 | Age, Family, Income, CCAvg, Mortgage, Securities Account, CD Account, Online, CreditCard |

P1: StandardScaler numerik. P2: RobustScaler numerik (median/IQR). P3: log1p pada Income, CCAvg, Mortgage, kemudian StandardScaler numerik. Age dan Family ikut scaling saat dipilih; biner tetap 0/1. Total 12 skenario.

ID, ZIP Code, Experience, Personal Loan, Education tidak menjadi fitur utama. Modul mempertahankan seluruh baris dan outlier. Missing, nilai nonfinite, fitur finansial negatif, serta biner invalid ditolak untuk diperiksa; tidak diperbaiki diam-diam. Education merupakan eksperimen tambahan terpisah. Input finansial harus dalam satuan dataset asli dan belum ditransformasi.

## Pemakaian untuk eksperimen
Letakkan preprocessing.py sejajar dengan kode pemodelan atau unggah ke folder kerja Colab.

```python
import pandas as pd
from preprocessing import prepare

df = pd.read_csv('Bank_Personal_Loan_Modelling.csv')
X, scaler = prepare(df, fs='FS1', pp='P2')
# Teruskan X ke K-Means. ID tetap di df, bukan di X.
```

Untuk memisahkan preprocessing dari modul pemodelan yang sudah ada, gunakan:
```python
from preprocessing import prepare, FEATURES, FIN, BIN
```
Ganti fungsi/konstanta preprocessing lama dengan import tersebut; pertahankan parameter K-Means dan fungsi fitting milik pemodelan. Modul ini tidak mendefinisikan PARAMS K-Means.

## Penyimpanan dan data baru
```python
import joblib
from preprocessing import transform_data

joblib.dump({'scaler': scaler, 'fs': 'FS1', 'pp': 'P2',
             'features': list(X.columns)}, 'preprocessing_final.joblib')
bundle = joblib.load('preprocessing_final.joblib')
X_baru = transform_data(data_baru, bundle['scaler'],
                        fs=bundle['fs'], pp=bundle['pp'])
# Gunakan model yang dilatih pada X dengan urutan fitur yang sama.
```
Jangan fit ulang scaler untuk prediksi nasabah baru. fs/pp harus diambil dari bundle yang sama, terutama P1 dan P3 yang sama-sama menggunakan StandardScaler. Model final rekomendasi: FS1/P2/K3/seed2 tanpa Education. Dashboard tetap perlu mendukung fitting dengan input K sesuai rancangan; modul ini dapat digunakan untuk semua K.

Validasi 12 skenario tercantum pada validasi_12_skenario.csv. Persyaratan yang digunakan untuk verifikasi: Python 3.12, numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0.
