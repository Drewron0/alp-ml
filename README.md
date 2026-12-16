# HealthCost Guard — MLOps Medical Cost Estimator & Risk Segmentation

An end-to-end machine learning, data validation, model safety verification, and MLflow MLOps prototype aligned with **Proposal ML v1** (*HealthCost Guard*), **SDG 3.4** (non-communicable disease prevention), **SDG 3.8** (financial risk protection), and **SDG 1.3**.

## Key Architecture & Engineering Highlights

- **Strict Data Validation Gate (`src/validation/insurance_validator.py`):** Verifies column schemas, exact data types (including rejecting Python booleans masquerading as integers, fractional values in integer fields, comma decimals, and non-finite `NaN`/`Inf` values), physiological bounds (`age 18-100`, `bmi 12.0-65.0 kg/m2`, `children 0-12`, `charges > 0`), and deduplicates exact rows (`1,338 -> 1,337`, rows `195` & `581`) before any train/test split. Reports persist cleanly to `models/insurance/validation_report.json`.
- **Zero-Leakage Preprocessing (`src/features/insurance_features.py`):** Fit-free WHO clinical feature engineering (`BMI >= 25` overweight, `BMI >= 30` obese, `smoker x bmi`, `smoker x obese`, `age^2`, `family_size`) without silent `.clip()` masking; all scalers and encoders fit strictly within `sklearn.pipeline.Pipeline` training folds.
- **8-Model Cross-Validation Tournament (`src/pipelines/train_insurance.py`):** Evaluates `OLS_LinearRegression`, `Poly2_Ridge`, `SVR_RBF_LogTarget`, `RandomForest`, `XGBoost`, `LightGBM`, `CatBoost`, and `MLP_NeuralNet` under stratified `80:20` splitting (`1,069` / `268`, `random_state=42`) and `5-fold` cross-validation ordered by `CV RMSE`.
- **Quantile Uncertainty & Unsupervised Risk Segmentation (`src/models/`):** Pairs LightGBM `P10–P90` prediction intervals with a non-crossing monotonicity guard (`0 < low <= point <= high`), `K-Means (k=4)` risk cohorts evaluated with Silhouette and Davies-Bouldin Index, and `DBSCAN (eps=0.95, min_samples=12)` density distance OOD flagging during live inference.
- **Automated 4-Gate Safety Audit & Fairness (`src/common/safety.py`):** Enforces generalization gap (`<= 0.06` & `Test R2 >= 0.84`), WHO clinical domain monotonicity (`>= $15,000` delta), finite predictions, and `P10–P90` empirical calibration (`65%-95%`), plus demographic slice audits (`sex` & `region`). Unsafe models are blocked from export and API serving (`503 Service Unavailable`).
- **MLOps & Legal Data Verification:** Tracks every experiment, dataset SHA-256 hash, validation report, model card, and champion registration in `mlops/mlflow.db`, verified externally against 16 public profiles from **CDC BRFSS**, **WHO Global Health Observatory**, and **World Bank Open Data (`CC BY 4.0`)**.
- **Lightweight Local Simulation UI (`src/api/` & `src/web/`):** Modular ES-module editorial interface (`api.js`, `state.js`, `sanitize.js`, `charts.js`, `simulatorView.js`, `mlopsView.js`) with `AbortController` race cancellation, XSS-safe DOM builders, keyboard accessibility, and permanently visible observational non-causal disclaimers (*van Geloven et al., 2020*).

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train, validate data, enforce safety gates, and register champion in MLflow
python -m src.pipelines.train_insurance

# 3. Verify external CDC BRFSS, WHO GHO, and World Bank public cohorts
python scripts/verify_real_data.py

# 4. Run full unit, adversarial validation, safety, and concurrency test suites
pytest -v tests/

# 5. Launch the local FastAPI simulation service and editorial web UI
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser, or run `mlflow ui --backend-store-uri sqlite:///mlops/mlflow.db --port 5000` to inspect MLflow experiment provenance directly.

## Repository Layout

- `docs/`: Implementation roadmap ([`PROTOTYPE_IMPLEMENTATION_TODO.md`](docs/PROTOTYPE_IMPLEMENTATION_TODO.md)), adversarial QA suite ([`QA_EDGE_CASE_TEST_CHECKLIST.md`](docs/QA_EDGE_CASE_TEST_CHECKLIST.md)), and research notes
- `src/config.py`: Centralized paths, clinical bounds, and modeling/safety hyperparameters
- `src/validation/`: Fail-fast batch and inference schema/domain validators
- `src/features/`: Stateless domain feature engineering and counterfactual comparisons
- `src/models/`: Quantile interval guard, DBSCAN OOD cluster bundle, and safety-gated prediction service
- `src/pipelines/`: Modular MLOps training & registry pipelines
- `src/api/` & `src/web/`: Local FastAPI simulation endpoints + modular accessible frontend
- `tests/`: Automated validation, leakage, safety-gate poisoning, API contract, and concurrency suites
- `.agents/skills/`: Custom project engineering and UI skills
