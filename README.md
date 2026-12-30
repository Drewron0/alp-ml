# HealthCost Guard

Simulator lokal untuk membandingkan estimasi tagihan medis tahunan di Amerika Serikat pada beberapa profil hipotetis sekaligus (dengan grafik biaya, selisih, sebaran BMI, tabel perbandingan, dan penyimpanan profil di browser).

Untuk pengembangan berbasis data riil, [definisi target dan kohort MEPS](data/meps_development/README.md) menetapkan tagihan penyedia layanan per orang per tahun dalam dolar AS 2015, di luar obat resep. Model simulator yang tersimpan masih berasal dari eksperimen MLv2.

Proposal MLv2 membandingkan Polynomial Regression dengan XGBoost pada data asuransi menggunakan pemisahan 855 data latih, 214 validasi, dan 268 uji. Detail protokol eksperimen, alasan parameter, dan batas akses tersedia di [docs/MLv2.md](docs/MLv2.md).

## Setup Lokal (Teammate)

Prasyarat: **Python 3.12** dan **Git**.

### 1. Clone repo dan buat virtual environment

```powershell
git clone https://github.com/Drewron0/alp-ml.git
cd alp-ml
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Untuk macOS / Linux, ganti perintah aktivasi venv dengan `source .venv/bin/activate`.

### 2. Latih model dan buat artefak lokal

```powershell
python -m src.pipelines.train_insurance
```

Perintah ini memvalidasi dataset, menjalankan seleksi kandidat pada eksperimen MLflow `sdg3_health_insurance_cost_MLv2`, menyimpan model terbaik dan `model_card.json` di `models/insurance/`, serta mencatat tracking lokal di `mlops/mlflow.db`.

### 3. Jalankan MLflow UI dan Simulator

Buka **dua terminal** dengan virtual environment yang sudah aktif.

Terminal 1 (MLflow Tracking):

```powershell
mlflow server --backend-store-uri sqlite:///mlops/mlflow.db --host 127.0.0.1 --port 5055
```

Terminal 2 (HealthCost Guard Web & API):

```powershell
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Akses di browser:
- Simulator UI: `http://127.0.0.1:8000`
- MLflow Tracking: `http://127.0.0.1:5055`

Catatan: Jika port `5055` sudah dipakai oleh instance MLflow lain di komputer Anda (misal muncul `WinError 10013` di Windows), cukup cek apakah `http://127.0.0.1:5055` sudah terbuka, atau gunakan port lain dan sesuaikan tautan MLflow.

### 4. Alternatif dengan Docker

Jika tidak ingin memasang Python lokal (pastikan Docker Desktop aktif dan versi native tidak sedang memakai port `8000`/`5055`):

```powershell
docker compose build
docker compose run --rm impactml-api python -m src.pipelines.train_insurance
docker compose up -d
```

### 5. Verifikasi cepat (opsional)

```powershell
pytest -v
```

Untuk catatan lengkap protokol pengujian, lihat [docs/MLv2.md](docs/MLv2.md).

## Endpoint Utama

- `GET /` - antarmuka web simulator HealthCost Guard.
- `GET /api/health` - status kesiapan model.
- `POST /api/predict/insurance` - estimasi satu profil.
- `POST /api/compare/insurance` - perbandingan dua profil (digunakan UI untuk membandingkan banyak profil terhadap acuan; `save_simulation: true` mencatat hasil ke MLflow lokal).
