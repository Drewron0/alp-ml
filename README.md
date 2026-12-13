# ImpactML Studio — SDG 3, 4, 9 & 16 Machine Learning & MLOps Platform

An end-to-end machine learning, model safety verification, and MLOps platform unifying three SDG-aligned projects into interactive notebooks, an MLflow 3 registry, a FastAPI inference service, and an Awwwards-inspired editorial + cyber-telemetry web application.

## Projects & SDG Alignment

| Module | Dataset | UN SDG Alignment | Primary ML Paradigms | Real-World Use Case |
|---|---|---|---|---|
| **01 HealthCost Guard** | Medical Cost Personal (`mirichoi0218/insurance`) | **SDG 3.4** (NCD Prevention) & **SDG 1.3** (Catastrophic Cost Shield) | OLS, Polynomial(deg=2)+Ridge, SVR (Log-Target), RF, XGBoost, LightGBM, CatBoost, MLP, Quantile Regression (P10–P90), K-Means & DBSCAN | Preventive Healthcare Cost & Lifestyle ROI Counterfactual Simulator |
| **02 EduEquity Advisor** | Student Performance Factors (`lainguyn123/student-performance-factors`) | **SDG 4.1 & 4.5** (Inclusive & Equitable Quality Education) | Regression + F2-Tuned At-Risk Classification (LogReg, Pruned Tree, RBF SVM, RF, XGB, LGBM, CatBoost, MLP), Isolation Forest, PCA + K-Means | Early-Warning School Counselor & Intervention Action Planner |
| **03 PhishGuard Sentinel** | PhiUSIIL Phishing URL (`archive.ics.uci.edu/dataset/967`) | **SDG 9** (Resilient Digital Infra) & **SDG 16** (Anti-Cybercrime) | Zero-Artifact Live URL+DOM Classifier (`GroupShuffleSplit` by Root Domain), URL-Only Fallback, Zero-Day Isolation Forest | Live Website URL & HTML DOM Threat Inspector w/ SSRF Guard |

## Key Scientific & Engineering Highlights

- **Zero Data Leakage:** All feature engineering (`InsuranceFeatureEngineer`, `StudentFeatureEngineer`), missing-value imputers, scalers, and Bayesian TLD priors are strictly fitted inside training folds.
- **PhiUSIIL Artifact & Shortcut Audit:** Notebook 3 empirically proves that 100% of legitimate rows in PhiUSIIL share `has_www=1`, `has_path=0`, `is_https=1`, and `URLSimilarityIndex=100.0`. The production model intentionally strips those shortcuts so live websites like `https://github.com/fastapi/fastapi` are classified accurately while modern `https://*.pages.dev` phishing is still caught.
- **Model Safety & Fairness Gates:** Every model passes generalization-gap checks, domain monotonicity invariants, subgroup parity audits (`sex`, `region`, `Gender`, `Family_Income`), quantile interval coverage / Brier calibration checks, and real-world external verification.
- **MLOps Stack:** MLflow experiment tracking + Model Registry (`mlops/mlflow.db`), FastAPI REST API + live HTML/JS studio (`src/api/app.py`, `src/web/`), Docker + Docker Compose, and GitHub Actions CI (`pytest`).

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train all models, run safety gates, and log to MLflow
python src/pipelines/train_all.py

# 3. Scrape & verify real external datasets (CDC/WHO/WB, UCI 320, OpenPhish)
python scripts/scrape_real_data.py
python scripts/verify_real_data.py

# 4. Run automated tests
pytest -v tests/

# 5. Launch the FastAPI inference backend + Web Studio
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser, or run `docker compose up --build` to launch both the FastAPI studio (`:8000`) and MLflow UI (`:5000`).

## Repository Layout

- `notebooks/`: Executed Jupyter notebooks (`01_health_insurance_sdg3.ipynb`, `02_student_performance_sdg4.ipynb`, `03_phishing_detection_sdg9_16.ipynb`)
- `src/features/`: Zero-leakage feature transformers & SSRF-safe live URL/DOM extractor
- `src/pipelines/`: Modular MLOps training & verification pipelines
- `src/api/` & `src/web/`: FastAPI serving layer + Awwwards-inspired editorial & cyber-telemetry studio
- `data/real_verification/`: Real external data scraped/fetched from CDC BRFSS, WHO GHO, World Bank, UCI 320, and OpenPhish along with verified predictions
- `models/`: Serialized champion pipelines & JSON model cards
- `.agents/skills/`: Custom workspace skills (`awwwards-ml-ui`, `sdg-mlops-standards`)
- `docs/research_notes.md`: SDG framing, dataset audits, and UI research notes
