# HealthCost Guard — MLOps Medical Cost Estimator & Risk Segmentation

An end-to-end machine learning, data validation, hyperparameter tuning, safety verification, and MLflow MLOps prototype aligned with **Proposal ML v1** (*HealthCost Guard*), **SDG 3.4** (NCD risk awareness), **SDG 3.8**, and **SDG 1.3**.

## Key Architecture & Engineering Highlights

- **Strict Data Validation Gate (`src/validation/insurance_validator.py`):** Verifies schemas, types (rejecting Python booleans, fractional discrete fields, comma decimals, and `NaN`/`Inf`), physiological bounds (`age 18-100`, `bmi 12.0-65.0 kg/m2`, `children 0-12`, `charges > 0`), and deduplicates exact rows (`1,338 -> 1,337`, row `581`) before any split. Saves [`models/insurance/validation_report.json`](models/insurance/validation_report.json).
- **Zero-Leakage Feature Engineering (`src/features/insurance_features.py`):** Encapsulates WHO (2026) overweight (`>= 25`) and obesity (`>= 30`) interaction features without silent `.clip()` masking, fitting all scalers/encoders strictly inside `sklearn.pipeline.Pipeline` folds.
- **Raw Baseline + Tuned 8-Model Tournament (`src/pipelines/train_insurance.py`):** Separately logs **`OLS_RawBaseline`** (raw 6 features only) alongside feature-engineered `OLS_WithFeatures` and 7 `GridSearchCV`-tuned models (`Poly2_Ridge`, `SVR_RBF_LogTarget`, `RandomForest`, `XGBoost`, `LightGBM`, `CatBoost`, `MLP_NeuralNet`)—recording every candidate combination as nested MLflow child runs.
- **Quantile Uncertainty & Unsupervised Sweeps (`src/models/`):** Enforces non-crossing `P10-P90` intervals (`0 < low <= point <= high`), evaluates a logged `K-Means` `k=2..6` sweep (`k=2` maximizes binary silhouette, while `k=4` separates clinical age/BMI tiers), and logs a `DBSCAN` sensitivity sweep + sorted `k-distance` elbow plot (`dbscan_kdistance.png`) to MLflow for live OOD outlier flagging (`eps=0.95`, `min_samples=12`).
- **Automated 4-Gate Safety Audit & Fairness (`src/common/safety.py`):** Verifies generalization gap (`<= 0.06` & `Test R2` beating raw baseline by `>= 0.05` / floor `0.84`), WHO domain monotonicity (`>= $15,000`), finite holdout outputs, and `P10-P90` empirical calibration inside the `n=268` binomial 95% confidence band (`75%-85%`), plus demographic slice parity (`sex` & `region`). Failed gates block artifact export and API serving (`503`).
- **Legal Benchmark & Behavioral Check (`scripts/verify_real_data.py`):** Primary dataset is Kaggle `mirichoi0218/insurance` (**ODbL / Open Database License**, simulated teaching corpus derived from Brett Lantz's *Machine Learning with R*). Qualitative monotonic sanity checks run on **16 public CDC BRFSS 2020 profiles** (10 Alabama, 6 Arizona; no real `charges` labels).
- **Lightweight Local Simulation UI (`src/api/` & `src/web/`):** Modular ES-module interface (`api.js`, `state.js`, `sanitize.js`, `charts.js`, `simulatorView.js`, `mlopsView.js`) with `AbortController` race cancellation, XSS-safe DOM builders, and permanently visible non-causal observational disclaimers (*van Geloven et al., 2020*).

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Validate data, run GridSearchCV + cluster sweeps, enforce gates, and log MLflow parent/child runs
python -m src.pipelines.train_insurance

# 3. Run qualitative monotonicity check on CDC BRFSS 2020 cohorts
python scripts/verify_real_data.py

# 4. Run full automated unit, validation, safety, and concurrency test suites
pytest -v tests/

# 5. Launch the local FastAPI simulation service and modular web UI
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```
