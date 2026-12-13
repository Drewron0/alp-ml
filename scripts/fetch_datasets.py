from __future__ import annotations

import gzip
import io
import shutil
import zipfile
from pathlib import Path
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"


def fetch_all(compress_phishing: bool = True) -> None:
    ins_dir = RAW_DIR / "insurance"
    stu_dir = RAW_DIR / "student_performance"
    phi_dir = RAW_DIR / "phishing"
    ins_dir.mkdir(parents=True, exist_ok=True)
    stu_dir.mkdir(parents=True, exist_ok=True)
    phi_dir.mkdir(parents=True, exist_ok=True)

    if not (ins_dir / "insurance.csv").exists():
        r = requests.get("https://www.kaggle.com/api/v1/datasets/download/mirichoi0218/insurance", timeout=30)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            z.extractall(ins_dir)
        print("Downloaded insurance.csv")

    if not (stu_dir / "StudentPerformanceFactors.csv").exists():
        r = requests.get("https://www.kaggle.com/api/v1/datasets/download/lainguyn123/student-performance-factors", timeout=30)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            z.extractall(stu_dir)
        print("Downloaded StudentPerformanceFactors.csv")

    csv_path = phi_dir / "phiusiil_phishing_url.csv"
    gz_path = phi_dir / "phiusiil_phishing_url.csv.gz"
    if not csv_path.exists() and not gz_path.exists():
        r = requests.get("https://archive.ics.uci.edu/static/public/967/data.csv", timeout=120, stream=True)
        r.raise_for_status()
        with open(csv_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=262144):
                f.write(chunk)
        print("Downloaded phiusiil_phishing_url.csv")

    if compress_phishing and csv_path.exists() and not gz_path.exists():
        with open(csv_path, "rb") as f_in, gzip.open(gz_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        print(f"Compressed phishing CSV -> {gz_path.name} ({gz_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    fetch_all()
