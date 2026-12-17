# HealthCost Guard — 4-Model Regression & MLOps Studio

An end-to-end machine learning, data validation, penalty tuning, safety verification, and MLflow MLOps prototype aligned with **Proposal ML v2** (*HealthCost Guard*), **SDG 3.4** (NCD risk awareness), **SDG 3.8**, and **SDG 1.3**.

## Key Architecture & Engineering Highlights

- **Strict Data Validation Gate (`src/validation/insurance_validator.py`):** Verifies schemas, types (rejecting Python booleans, fractional discrete fields, comma decimals, and `NaN`/`Inf`), physiological bounds (`age 18-100`, `bmi 12.0-65.0 kg/m2`, `children 0-12`, `charges > 0`), and deduplicates exact rows (`1,338 -> 1,337`, row `581`) before any split. Saves [`models/insurance/validation_report.json`](models/insurance/validation_report.json).
- **Zero-Leakage Polynomial & Interaction Features (`src/features/insurance_features.py`):** Builds `age^2`, `bmi^2`, and `bmi * smoker` alongside indicator-encoded categorical variables with reference categories (`drop='first'`), fitting all `StandardScaler` statistics strictly inside training splits without silent `.clip()` masking.
- **Exact 4-Model Regression Suite (`src/pipelines/train_insurance.py`):** Evaluates **`OLS_LinearRegression`** (raw 6-feature baseline), **`Polynomial_Regression`** (`age^2, bmi^2, bmi*smoker`), **`Ridge_Regression`** (`L2` penalty), and **`Lasso_Regression`** (`L1` penalty) on a two-stage stratified split (`855` train / `214` validation for penalty tuning and champion selection, retrained on `1,069` dev rows and tested on `268` holdout rows)—logging all 14 penalty child runs and metrics to MLflow.
- **Automated 3-Gate Safety Audit & 3-Axis Fairness (`src/common/safety.py`):** Verifies generalization gap (`<= 0.06` & `Test R2` beating raw baseline cleanly with floor `0.80`), WHO clinical domain monotonicity (`>= $15,000`), and finite holdout outputs, plus subgroup residual audits across **`sex`**, **`region`**, and **`smoking_bmi`** (`MAE`, `RMSE`, `max_abs_err`, `mean_bias`). Failed gates block artifact export and API serving (`503`).
- **Legal Benchmark & Behavioral Check (`scripts/verify_real_data.py`):** Primary dataset is Kaggle `mirichoi0218/insurance` (**ODbL / Open Database License**, simulated teaching corpus derived from Brett Lantz's *Machine Learning with R*). Qualitative monotonic sanity checks can also be run on **16 public CDC BRFSS 2020 profiles** (10 Alabama, 6 Arizona; no real `charges` labels).
- **Lightweight Local Simulation UI (`src/api/` & `src/web/`):** Modular FastAPI + ES-module interface with `POST /api/predict/insurance` and `POST /api/compare/insurance` (supporting direct **Age Q1 27 vs Q3 51** and **Smoker No vs Yes** hypothetical comparisons), XSS-safe DOM rendering, and permanently visible non-causal observational disclaimers (*van Geloven et al., 2020*).

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Validate data, train 4 regression models, enforce safety gates, and log MLflow runs
python -m src.pipelines.train_insurance

# 3. Execute the project notebook non-interactively
jupyter nbconvert --to notebook --execute --inplace notebooks/01_health_insurance_sdg3.ipynb

# 4. Run full automated unit, validation, safety, and concurrency test suites
pytest -v tests/

# 5. Launch the local FastAPI simulation service and modular web UI
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```
