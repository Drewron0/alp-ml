# HealthCost Guard

Simulator lokal untuk membandingkan estimasi tagihan medis dua profil hipotetis. Proposal MLv2 membandingkan Polynomial Regression dengan XGBoost pada data asuransi, memakai pemisahan 855 latih, 214 validasi dan 268 uji.

[Panduan menjalankan simulator dan MLflow, protokol pengujian, serta alasan setiap pilihan parameter](docs/MLv2.md)

Training melalui `python -m src.pipelines.train_insurance` mencatat kandidat pada eksperimen `sdg3_health_insurance_cost_MLv2`. Run seleksi berisi tabel perbandingan. Run evaluasi memuat hasil holdout, audit subkelompok, simulasi referensi dan model terdaftar. Riwayat eksperimen terdahulu tetap tersedia di tracking store lokal.

Endpoint simulator adalah `POST /api/compare/insurance`. Prediksi satu profil tersedia melalui `POST /api/predict/insurance`.
