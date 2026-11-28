# Catatan Penyempurnaan Integrasi TK2

Dokumen ini menjelaskan perubahan pada paket integrasi. Perubahan dilakukan terhadap struktur dan rancangan eksperimen yang sudah ada; tidak mengganti dataset, feature set, ruang eksperimen, ataupun hasil penelitian yang telah tersimpan.

## Perubahan kode

1. `src/scaling.py`
   - Validasi nilai negatif pada Income, CCAvg, dan Mortgage berlaku untuk P1, P2, dan P3.
   - Menambahkan `transform_data(df, scaler, scenario)` untuk inferensi/transformasi data baru tanpa fit ulang.
   - Memvalidasi tipe scaler, keberadaan metadata nama fitur, dan urutan kolom.
   - Memastikan data input tidak dimutasi.
2. `app.py` — Data & EDA
   - Menambahkan tab Audit domain & outlier.
   - Menampilkan nilai finansial negatif/nol/positif, Experience negatif, audit ZIP Code, serta tabel kandidat outlier IQR.
   - Tidak menghapus outlier atau mengubah dataset.
3. `app.py` — Evaluation
   - Menampilkan kurva Elbow K=1–10 dari artefak `elbow_k1_k10.csv`.
   - Artefak baseline tetap terpisah dari 1.080 fitting K-Means utama.
4. `tests/test_preprocessing_pipeline.py`
   - Uji 12 kombinasi FS1–FS4 × P1–P3, transform tanpa fit ulang, validasi domain, urutan kolom, dan non-mutasi input.
5. `README.md`
   - Panduan instalasi, metodologi, struktur, pengujian, artefak, dan troubleshooting.

## Hasil uji yang harus dijalankan pada lingkungan pengguna

Jalankan `python -m unittest discover -s tests -v` dan `python -m compileall -q app.py src tests`. Uji UI Streamlit dan runtime FasterPAM bergantung pada dependensi dan lingkungan lokal; hasil uji sintaks/unit tidak boleh disamakan dengan uji interaksi UI penuh.

## Batasan yang tetap dipertahankan

- Outlier IQR hanya ditandai untuk ditinjau; tidak otomatis dihapus.
- Nilai nol pada CCAvg/Mortgage tetap dipertahankan.
- Experience tidak masuk FS1–FS4.
- Education tetap atribut deskriptif/eksperimen tambahan, bukan fitur default.
- K-Means tetap 1.080 fitting (K=2–10); baseline K=1 hanya untuk grafik Elbow.
- K-Medoids tetap pembanding pada FS1/P2/K=3, 10 seed per metode.
- Audit reproduksi sebelumnya memiliki satu konfigurasi dengan selisih numerik kecil; jangan menyebut hasil 100% identik.
