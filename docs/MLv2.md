# HealthCost Guard · eksperimen MLv2

## Menjalankan lokal

Dari root proyek dengan Python 3.12, aktifkan virtual environment dan instal `pip install -r requirements.txt`. Jalankan `python -m src.pipelines.train_insurance`. Buka dua terminal dalam environment yang sama.

```powershell
mlflow server --backend-store-uri sqlite:///mlops/mlflow.db --host 127.0.0.1 --port 5055
```

```powershell
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Buka simulator di http://127.0.0.1:8000 dan Tracking di http://127.0.0.1:5055. Di eksperimen sdg3_health_insurance_cost_MLv2, pilih **Selection MLv2**. Unduh validation_comparison.json atau bandingkan child runs dengan metrik val_rmse. Evaluation memuat signature, model terdaftar, audit galat per kelompok, tiga gate dan perbandingan hipotetis. Simpan database dan folder mlruns bersama. URI artefak lokal absolut memerlukan lokasi filesystem yang sama saat training dan membuka UI. Untuk Docker, gunakan `docker compose build`, lalu `docker compose run --rm impactml-api python -m src.pipelines.train_insurance` dan `docker compose up -d`. Compose memakai volume tracking dan model tersendiri agar path /app konsisten. Jalankan versi native atau Docker pada satu waktu karena keduanya memakai port yang sama.

## Angka yang menentukan eksperimen

| Keputusan | Alasan dan cara membaca alternatif |
|---|---|
| Dua split 80:20 | Proposal menyisihkan 268 observasi untuk evaluasi akhir. Dari 1.069 observasi pengembangan, 855 untuk fit, 214 untuk memilih konfigurasi. Proporsi tetap agar seluruh kandidat dapat dibandingkan. |
| Seed 42 dan empat kuartil | Seed tetap membuat pembagian dapat diulang. Stratifikasi berdasarkan status merokok dan empat kelompok tagihan menjaga representasi kasus mahal. Indeks tersimpan di split_indices.json. Seed dan proporsi bukan hasil optimasi. |
| Polynomial, derajat 1 atau 2 | Derajat 1 menjadi kontrol. Derajat 2 menambah usia² dan BMI² untuk menguji kelengkungan. Interaksi BMI × perokok diuji aktif/nonaktif pada kedua derajat. OLS memakai intercept dan satu kategori referensi per variabel untuk menghindari kolinearitas dummy. |
| XGBoost, kedalaman 2, 3, 4 | Rentang pohon dangkal proposal. Pohon lebih dalam memungkinkan interaksi lebih kompleks. |
| 100 atau 300 pohon, laju 0,03 atau 0,1 | Bandingkan ensemble pendek dan panjang dengan langkah pembaruan kecil dan besar. Efek masing-masing dibaca pada kedalaman, penalti dan parameter lain yang sama. |
| Penalti L2 1 atau 5 | Bandingkan regularisasi bobot daun standar dengan penyusutan lebih kuat. Seluruh 24 kombinasi diuji. |
| hist, squared error, satu thread | Algoritme histogram untuk data tabular, objektif kuadrat sesuai RMSE, satu thread untuk membatasi sumber daya. Parameter pustaka lainnya tetap pada default versi terpasang. Setiap child run menyimpan pipeline_parameters.json dan XGBoost juga menyimpan konfigurasi booster efektif. |
| RMSE, MAE, R² | Pilih RMSE validasi terkecil karena memberi bobot lebih pada kesalahan besar. MAE dalam USD dan R² melengkapi interpretasi. Holdout dipakai sesudah seleksi. |
| Gap absolut R² ≤ 0,06, R² uji ≥ 0,80, selisih ≥ USD 15.000, prediksi berhingga | Ambang penerimaan dari proposal. Mengubah ambang mengubah keputusan ekspor, bukan prediksi. Dua profil pembanding memakai usia 28, perempuan, tanpa anak, southwest, dengan BMI 22,5 vs 35 dan status merokok berbeda. Angka ini contoh tetap untuk menguji kontras. |
| BMI 30, usia 27 dan 51 | Batas kelompok audit merokok × BMI dan kuartil usia proposal. Skenario usia dan status merokok mengubah satu atribut. Profil dasar hipotetis memakai BMI 29 dan satu anak. Selisih merupakan asosiasi. |
| 12 pengacakan per fitur | Rata-rata perubahan skor pada permutasi untuk deskripsi kontribusi. Jumlah pengulangan tetap untuk membatasi waktu. |

Semua nilai kandidat mempunyai skor pengukuran. Nilai tetap protokol, contoh profil, dan default pustaka tidak diseleksi lewat tuning. Tabel parameter_effects.json mengisolasi perubahan satu parameter dari konfigurasi terbaik tiap keluarga. split_sensitivity.json mengulang validasi di data pengembangan dengan seed 7, fraksi validasi 25% atau tiga kelompok tagihan. Skor tersebut memakai komposisi baris berbeda. gate_sensitivity.json menunjukkan apa yang terjadi dengan ambang gap 0,01, R² minimum 0,90 atau selisih USD 35.000. Semua diagnostik itu terpisah dari seleksi model.

## Batas akses

SQLite, joblib dan artefak hanya untuk pengguna lokal tepercaya. Setup lokal memakai loopback dan tidak menyediakan login atau TLS. Untuk akses jaringan diperlukan autentikasi, otorisasi, TLS dan pembatasan akses penyimpanan. Perlindungan Host/CORS MLflow berbeda fungsinya dari autentikasi. Lihat [dokumentasi jaringan MLflow](https://mlflow.org/docs/latest/self-hosting/security/network/).


## Cakupan data dan riwayat evaluasi

Form dan API simulasi menerima usia 18–64, BMI 16–53, serta 0–5 anak sesuai proposal. Data sumber memiliki BMI 15,96–53,13. Nilai asli tersebut dipertahankan dalam training. Pada eksperimen sensibilitas tiga kelompok tagihan, salah satu strata perokok hanya berisi satu baris sehingga pembagian stratified tidak dapat dijalankan. Tabel mencatat status tersebut.

Pipeline memilih pemenang sebelum membaca skor holdout. Prototipe sebelumnya pernah mengevaluasi model lain pada pembagian holdout yang sama. Skor akhir merupakan evaluasi internal dataset ini. Demonstrasi untuk tim dan penyerahan laporan akhir mengikuti jadwal proposal.
