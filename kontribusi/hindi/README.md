# Kontribusi Hindi — Feature Selection dan Evaluasi

## Isi
- kode/preprocessing.py: FS1–FS4 dan P1–P3; prepare untuk fitting dan transform_data untuk data baru.
- kode/PANDUAN.md: definisi, validasi dan contoh pemakaian.
- kode/validasi_12_skenario.csv: bukti kesamaan 12 matriks dengan implementasi eksperimen yang diperiksa.
- notebooks/Preprocessing_EDA.ipynb: notebook BAB III asli, dinormalkan ekstensi menjadi .ipynb. Upload dataset CSV saat diminta di Colab. Output notebook masuk output_laporan pada runtime, tidak diperlukan untuk import modul.
- evaluasi/: ringkasan 108 konfigurasi, audit reproduksi, tabel Elbow, profil final, uji Education dan grafik.

## Keputusan tim
FS1/P2/K3, seed 2, tanpa Education. K=3 adalah rekomendasi/default, aplikasi tetap harus menjalankan fitting sesuai input K pengguna.

