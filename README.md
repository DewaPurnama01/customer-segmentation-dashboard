# Customer Segmentation Dashboard — TK2

Aplikasi Streamlit untuk eksplorasi data, preprocessing, eksperimen segmentasi nasabah dengan K-Means, evaluasi internal, profiling cluster, perbandingan K-Means/K-Medoids, dan ekspor hasil.

## 1. Kebutuhan lingkungan

- Python 3.10 atau lebih baru (proyek diuji pada Python 3.13.5).
- Git (opsional, untuk pengelolaan versi).
- Windows, Linux, atau macOS.
- Dataset bawaan: `data/raw/Bank_Personal_Loan_Modelling.csv`.

## 2. Instalasi dan menjalankan aplikasi

Jalankan dari direktori utama proyek.

**Windows CMD:**

```bat
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

**Windows PowerShell:**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Jika PowerShell menolak aktivasi, gunakan CMD atau jalankan `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` pada sesi PowerShell tersebut. Buka alamat lokal yang ditampilkan Streamlit (umumnya `http://localhost:8501`).

## 3. Struktur direktori penting

```text
app.py                         # Antarmuka Streamlit
src/
  data_preprocessing.py        # Baca dan validasi dataset
  feature_selection.py         # Definisi FS1–FS4
  scaling.py                   # P1–P3, fit dan transform scaler
  clustering.py                # K-Means dan validasi parameter
  evaluation.py                # Metrik evaluasi
  experiment_runner.py         # Eksperimen utama
  kmedoids_model.py            # Model K-Medoids
  comparison_runner.py         # Eksperimen pembanding
  cluster_profiling.py         # Profil cluster
  visualization.py             # Visualisasi
  export.py                    # Ekspor CSV/Excel
 data/raw/                     # Dataset sumber
 results/experiments/          # Hasil eksperimen K-Means
 results/perbandingan/         # Hasil perbandingan 20 fitting
 results/exports/              # Hasil ekspor
 kontribusi/hindi/             # Notebook dan artefak audit preprocessing/EDA
 notebooks/                    # Notebook eksperimen K-Means
 tests/                        # Pengujian otomatis
 docs/                         # Catatan metodologi dan integrasi
```

## 4. Rancangan eksperimen yang dipertahankan

### Feature set

| Kode | Fitur |
|---|---|
| FS1 | Income, CCAvg, Mortgage |
| FS2 | Age, Family, Income, CCAvg, Mortgage |
| FS3 | Income, CCAvg, Mortgage, Securities Account, CD Account, Online, CreditCard |
| FS4 | Age, Family, Income, CCAvg, Mortgage, Securities Account, CD Account, Online, CreditCard |

`ID`, `ZIP Code`, dan `Personal Loan` tidak digunakan sebagai input clustering. `Education` dan `Experience` dapat ditinjau secara deskriptif, tetapi tidak termasuk FS1–FS4.

### Preprocessing

- P1: StandardScaler pada fitur non-biner.
- P2: RobustScaler pada fitur non-biner.
- P3: log1p untuk Income, CCAvg, Mortgage, lalu StandardScaler.
- Fitur biner tetap 0/1 dan tidak di-scaling.
- Nilai finansial negatif ditolak pada seluruh skenario. Nilai nol tidak dihapus.
- Tidak ada penghapusan outlier otomatis.
- `preprocess_features()` melakukan fit; `transform_data()` menggunakan scaler yang sudah fit tanpa fit ulang. Gunakan feature set, urutan kolom, dan skenario yang sama.

### K-Means

Eksperimen utama memuat 4 feature set × 3 preprocessing × 9 nilai K (2–10) × 10 random state = 1.080 fitting. Metrik: Inertia (lebih rendah; dibaca sebagai kurva Elbow), Silhouette (lebih tinggi), dan Davies–Bouldin Index (lebih rendah). Tidak menggunakan accuracy karena ini pembelajaran tanpa label target.

Baseline Elbow K=1–10 disimpan terpisah pada `kontribusi/hindi/evaluasi/elbow_k1_k10.csv`; K=1 tidak dicampur ke 1.080 eksperimen utama.

### Perbandingan K-Means dan K-Medoids

Perbandingan terbatas pada FS1/P2/K=3, masing-masing 10 seed (20 fitting). Ini eksperimen pembanding khusus, bukan pengganti ruang eksperimen K-Means 1.080 fitting. K-Medoids menggunakan jarak Euclidean dan dapat memerlukan memori besar karena matriks jarak penuh.

## 5. EDA dan interpretasi

Halaman Data & EDA menyajikan struktur dan statistik deskriptif, distribusi, skewness, box plot, korelasi Pearson, distribusi Education, audit nilai finansial, Experience negatif, ZIP Code, dan ringkasan kandidat outlier metode 1,5 × IQR. Kandidat outlier adalah penanda eksploratif, bukan kesalahan otomatis. Data asli tidak dimodifikasi oleh audit.

## 6. Menjalankan pengujian

```bat
python -m unittest discover -s tests -v
```

Pengujian preprocessing terarah:

```bat
python -m unittest tests.test_preprocessing_pipeline -v
```

Pemeriksaan sintaks:

```bat
python -m compileall -q app.py src tests
```

## 7. Lokasi artefak hasil

- `results/experiments/experiment_results.csv`: 1.080 hasil fitting K-Means.
- `results/perbandingan/`: hasil fitting dan ringkasan K-Means/K-Medoids.
- `kontribusi/hindi/evaluasi/`: audit reproduksi, ARI, agregasi, profil, eksperimen Education, dan Elbow K=1–10.
- `results/exports/`: file ekspor aplikasi.

Hasil CSV eksperimen yang sudah tersedia merupakan artefak penelitian. Jangan mengubahnya secara manual untuk menyesuaikan tampilan aplikasi; jika eksperimen diulang, simpan salinan hasil lama terlebih dahulu.

## 8. Troubleshooting

- `streamlit is not recognized`: pastikan `.venv` aktif dan `pip install -r requirements.txt` selesai.
- Modul tidak ditemukan: jalankan perintah dari direktori utama proyek, bukan dari dalam `src`.
- Dataset tidak ditemukan: pastikan file CSV berada di `data/raw/` dengan nama yang sesuai.
- K-Medoids kehabisan memori: tutup aplikasi lain atau jalankan perbandingan pada mesin dengan RAM memadai; matriks jarak 5.000 × 5.000 float64 sendiri sekitar 200 MB, belum termasuk overhead.
- Hasil audit numerik berbeda tipis antar lingkungan: catat versi Python, NumPy, scikit-learn, dan seed; jangan menyimpulkan identik hanya dari pembulatan tabel.

## 9. Catatan reproduksibilitas

Artefak audit yang disertakan mencatat 1.079 dari 1.080 konfigurasi cocok pada pemeriksaan reproduksi terdahulu; satu konfigurasi FS1/P3/K=9/seed=1 menunjukkan selisih kecil pada inertia, Silhouette, DBI, dan ukuran cluster. Karena itu, hasil tersebut harus ditulis sebagai temuan audit yang masih perlu ditelusuri, bukan dinyatakan 100% identik.
