# HealthCost Guard — Prototype Implementation TODO Checklist

> **Scope & Design Philosophy:** This implementation blueprint translates **`Proposal ML v1`** (*HealthCost Guard*) into an enterprise-grade, clean modular system built specifically as a focused right-sized prototype—robust enough to evolve cleanly into production without unnecessary cloud/Kubernetes bloat. Every decision, threshold, and metric traces directly back to the proposal, dataset evidence, and Sem 5 MLOps standards.

---

## Global Rules Before Writing Any Code

- [x] **Rule 0.1 — Single-Domain Proposal Scope:** Align the active codebase cleanly with **`Proposal ML v1`** (*HealthCost Guard* on `mirichoi0218/insurance`) so modules, MLflow experiments, tests, and the UI simulation portal center unambiguously on health insurance risk prediction (keeping or archiving multi-domain exploration cleanly without breaking traceability).
- [x] **Rule 0.2 — Language & Commenting Hygiene:** Write all Python/JS code, docstrings, log messages, and comments in English. Place single-line comments (`#` or `//`) **only** at the top of major logical sections explaining what the block does (zero inline comments, zero internal numbering inside comments; `TODO: <reason>` comments allowed when flagging intentional follow-up work).
- [x] **Rule 0.3 — Strict Typing & Logging:** Use full type annotations (`from __future__ import annotations`, explicit parameter and return types) on every function and method. Use `logging.getLogger(__name__)` across all `src/` modules—zero bare `print()` statements in library/API code.
- [x] **Rule 0.4 — Git Identity & Clean Commits:** Verify `git config user.name` is `Drewron0` and `user.email` is `aaronhans0606@gmail.com`. Write commit messages and branch names as plain descriptive English sentences—**never** use `feat/`, `feat:`, `fix/`, or similar prefixes, and **never** add AI `Co-authored-by` trailers.

---

## Phase 1: Centralized Configuration & Environment Foundation

- [x] **1.1 Create Centralized Configuration Module (`src/config.py`)**
  - [x] Define path configuration resolving `REPO_ROOT`, `RAW_DATA_PATH` (`data/raw/insurance/insurance.csv`), `REAL_VERIFICATION_DIR` (`data/real_verification/`), `MODELS_DIR` (`models/insurance/`), `MLFLOW_DB` (`mlops/mlflow.db`), `MLFLOW_ARTIFACTS_DIR` (`mlops/mlruns`), and `WEB_DIR` (`src/web/`).
  - [x] Support optional `.env` / environment-variable overrides (`MLFLOW_TRACKING_URI`, `HEALTHCOST_LOG_LEVEL`, `HEALTHCOST_HOST`, `HEALTHCOST_PORT`) with deterministic local defaults.
  - [x] Centralize all clinical and data-validation constants (zero magic numbers buried inside logic):
    - `AGE_MIN = 18`, `AGE_MAX = 100`
    - `BMI_MIN = 12.0`, `BMI_MAX = 65.0`, `WHO_OVERWEIGHT_BMI = 25.0`, `WHO_OBESE_BMI = 30.0`
    - `CHILDREN_MIN = 0`, `CHILDREN_MAX = 12`
    - `ALLOWED_SEX = ("female", "male")`, `ALLOWED_SMOKER = ("no", "yes")`, `ALLOWED_REGION = ("northeast", "northwest", "southeast", "southwest")`
  - [x] Centralize all modeling, clustering, and safety-gate hyperparameters:
    - `RANDOM_STATE = 42`, `TEST_SIZE = 0.20`, `CV_FOLDS = 5`
    - `RIDGE_ALPHA = 10.0`, `SVR_C = 15.0`, `SVR_EPSILON = 0.08`
    - `QUANTILE_LOW = 0.10`, `QUANTILE_HIGH = 0.90`
    - `KMEANS_CLUSTERS = 4`, `KMEANS_N_INIT = 20`, `DBSCAN_EPS = 0.95`, `DBSCAN_MIN_SAMPLES = 12`
    - `SAFETY_MAX_R2_GAP = 0.06`, `SAFETY_MIN_TEST_R2 = 0.84`, `SAFETY_MIN_MONOTONIC_DELTA = 15000.0`
    - `CALIBRATION_MIN_COVERAGE = 0.65`, `CALIBRATION_MAX_COVERAGE = 0.95`
  - **Done Criteria:** Modifying any bound or hyperparameter requires editing `src/config.py` once; static search confirms zero duplicated magic thresholds inside training/validation functions.

- [x] **1.2 Standardize Structured Logging Setup (`src/common/logging_config.py`)**
  - [x] Configure consistent logger formatting (`%(asctime)s | %(levelname)s | %(name)s | %(message)s`) once at entrypoint initialization without adding duplicate handlers on repeated imports.
  - [x] Suppress noisy third-party banners (`MLFLOW_DISABLE_AGENT_HINT="1"`, `LOKY_MAX_CPU_COUNT`).
  - **Done Criteria:** All pipeline modules and FastAPI handlers emit clean structured logs.

---

## Phase 2: Data Validation Gate (Bu Theresia MLOps Standard)

- [x] **2.1 Build Strict Schema & Domain Validator (`src/validation/insurance_validator.py`)**
  - [x] Define `ValidationIssue` (`field`, `row_index`, `code`, `message`) and `ValidationReport` (`passed`, `mode`, `raw_rows`, `valid_rows`, `duplicate_rows_removed`, `duplicate_indices`, `issues`, `data_sha256`, `timestamp_utc`) dataclasses with `.to_dict()` JSON serialization (`allow_nan=False`).
  - [x] Implement **fail-fast batch dataset validator** (`validate_training_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport]`):
    - Enforce exact schema (`["age", "sex", "bmi", "children", "smoker", "region", "charges"]`): reject missing columns, reject unexpected schema drift/extra columns unless explicitly configured.
    - **Reject Python booleans explicitly** before numeric validation (`bool` subclasses `int` in Python; `True`/`False` must never pass as `1`/`0`).
    - Reject nulls, `None`, `NaN`, and `+/-inf` anywhere in features or target.
    - Reject malformed numeric strings (e.g., `"30,5"`, `"nan"`, `""`, whitespace-only `"   "`, script/SQL strings) with exact column + row diagnostics instead of silently coercing to `NaN` or clipping.
    - Normalize outer whitespace & ASCII lowercase on categorical strings (`sex`, `smoker`, `region`), then validate strictly against `ALLOWED_*` allow-lists; reject arbitrary strings or abbreviations (`"M"`, `"unknown"`).
    - Enforce strict whole-number check on `age` and `children` (`34.5` or `1.2` rejected, never truncated silently).
    - Enforce physiological bounds (`18 <= age <= 100`, `12.0 <= bmi <= 65.0`, `0 <= children <= 12`, `charges > 0.0`).
    - Detect **exact duplicate records BEFORE `train_test_split`**, log exact zero-based duplicate indices (`195` & `581` on Kaggle `insurance.csv`), drop duplicates leaving `1,337` unique rows, verify minimum sample count (`>= 40` so stratified target quartiles cannot collapse), and compute deterministic SHA-256 checksum.
  - [x] Implement **fail-fast inference validator** (`validate_inference_dataframe(df: pd.DataFrame)`) enforcing identical schema/type/range rules minus `charges`, raising structured `DataValidationError` mapped directly to HTTP `422`.
  - [x] Save `models/insurance/validation_report.json` on every training run for presentation & MLOps traceability.
  - **Done Criteria:** Any malformed, out-of-range, `bool`, `NaN`, duplicate, or schema-drifted input produces clear structured diagnostics and fails *before* preprocessing or training runs.

---

## Phase 3: Zero-Leakage Feature Engineering & Counterfactual Engine

- [x] **3.1 Refactor Stateless Feature Transformer (`src/features/insurance_features.py`)**
  - [x] Keep `InsuranceFeatureEngineer(BaseEstimator, TransformerMixin)` fit-free (`fit` returns `self`) and strictly **side-effect-free** (copy input slice cleanly; never mutate caller's DataFrame).
  - [x] **Remove silent `.clip()` clamping from transform** (dirty bounds must fail loudly at `DataValidator` upstream rather than being masked silently); assert finite numeric outputs at return boundary.
  - [x] Generate WHO-grounded interaction features (`bmi >= 25.0`, `bmi >= 30.0`, `bmi_excess_25`, `age_sq`, `smoker_x_bmi`, `smoker_x_obese`, `smoker_x_age`, `family_size`, `has_children`) with deterministic column order constant.
  - **Done Criteria:** Training preprocessing and online inference compute bit-for-bit identical transformed features while preserving caller DataFrame immutability.

- [x] **3.2 Harden What-If Counterfactual Simulator**
  - [x] Compute predictive comparison scenarios (`smoking_cessation`, `bmi_normalization` toward WHO normal `< 25.0`, `combined_ncd_prevention`, and `preventive_protection_buffer` when baseline is already healthy).
  - [x] Guarantee `projected_cost >= 0.0` and explicit finite numeric outputs across boundary cases (`bmi == 25.0`, `smoker == "yes"` on healthy BMI, etc.).
  - [x] Include explicit metadata marking every comparison as observational predictive association (*van Geloven et al., 2020*), never causal clinical claims.
  - **Done Criteria:** Counterfactual list never returns empty arrays, `NaN`, negative savings percentages, or causal wording.

---

## Phase 4: Multi-Paradigm Training, Quantiles, Clustering & Safety Gates

- [x] **4.1 Zero-Leakage Stratified Split & 9-Row Tuned Tournament (`src/pipelines/train_insurance.py`)**
  - [x] Execute `validate_training_dataframe` upfront; abort pipeline cleanly if invalid.
  - [x] Perform stratified `80:20` split (`random_state=42`) across **8 strata** (`smoker` × 4 `charges` quartiles), producing `1,069` development rows and `268` holdout rows.
  - [x] Assert **zero row-hash overlap** between `X_train` and `X_test`.
  - [x] Encapsulate `StandardScaler`, `PolynomialFeatures(degree=2, include_bias=False)`, and `OneHotEncoder(handle_unknown="error")` (strict vocabulary enforced upstream) inside per-candidate `sklearn.pipeline.Pipeline` objects.
  - [x] Evaluate **`OLS_RawBaseline`** (raw 6 features) + all **8 engineered models** with `GridSearchCV` (logging every candidate as nested MLflow child runs across `51` child runs) under `KFold(n_splits=5, shuffle=True, random_state=42)`:
    1. `OLS_RawBaseline` (Raw 6-feature baseline — isolates engineered interaction gain)
    2. `OLS_WithFeatures` (Champion linear model with clinical interactions)
    3. `Poly2_Ridge` (GridSearchCV over `alpha`)
    4. `SVR_RBF_LogTarget` (GridSearchCV over `C`, `epsilon`, `log1p/expm1`)
    5. `RandomForest` (GridSearchCV over `max_depth` in `{3, 4, 5, 7}`)
    6. `XGBoost` (GridSearchCV over `max_depth`, `learning_rate`, `subsample=0.85, colsample_bytree=0.85`)
    7. `LightGBM` (GridSearchCV over `max_depth`, `num_leaves`, `learning_rate`)
    8. `CatBoost` (GridSearchCV over `depth`, `l2_leaf_reg`)
    9. `MLP_NeuralNet` (GridSearchCV over `hidden_layer_sizes`, `alpha`)
  - [x] Select champion by lowest **`cv_rmse`**; store complete 9-row leaderboard (`cv_r2`, `cv_mae`, `cv_rmse`, `train_r2`, `test_r2`, `test_mae`, `test_rmse`).
  - **Done Criteria:** Deterministic leaderboard across runs; zero train/test leakage; full child-run auditability.

- [x] **4.2 Quantile Uncertainty (`P10–P90`) & Non-Crossing Invariant**
  - [x] Fit LightGBM quantile regressors at `alpha=0.10` and `alpha=0.90` strictly on `X_train`.
  - [x] Implement ordered interval enforcement helper (`ensure_ordered_interval(q10, point, q90)`) clamping negative lower bounds (`> 0`) and fixing quantile crossings (`low <= point <= high`) on sparse OOD profiles, recording adjustment diagnostics.
  - [x] Measure empirical holdout interval coverage and enforce the 95% binomial bound (`n=268`, `80% ± 4.8%` -> `[0.75, 0.85]`) calibration gate.
  - **Done Criteria:** Guaranteed non-inverted positive intervals (`0 < P10 <= point <= P90`) across 100% of grid inputs.

- [x] **4.3 Unsupervised Cohort Clustering & OOD Density Flagging**
  - [x] Fit `StandardScaler + KMeans(n_clusters=4, n_init=20, random_state=42)` strictly on `X_train`'s 5 risk features (`age, bmi, children, is_smoker, smoker_x_bmi`) with zero access to `charges`, plus run and log full `k=2..6` sweep (documenting statistical peak at `k=2` vs clinical `2x2` domain choice `k=4`).
  - [x] Assign dynamic phenotype cohort labels cleanly (`Critical NCD Synergy`, `Tobacco Risk Cohort`, `Mature Preventive Cohort`, `Family Baseline Cohort`, `Young Low-Risk Cohort`).
  - [x] Run `DBSCAN(eps=0.95, min_samples=12)` justified via 9-configuration sensitivity sweep (`eps` in `{0.75, 0.95, 1.15}`, `min_samples` in `{8, 12, 16}`) and logged k-distance elbow artifact (`dbscan_kdistance.png`) so inference flags OOD user profiles whose nearest core neighbor exceeds `eps = 0.95`.
  - **Done Criteria:** Inference surfaces cohort label + `is_density_outlier` flag transparently.

- [x] **4.4 Automated 4-Gate Safety Audit, Subgroup Fairness & MLflow Registry**
  - [x] Implement and enforce all **4 automated Safety Gates** (`src/common/safety.py`):
    1. Generalization Gap (`|train_r2 - test_r2| <= 0.06` AND `test_r2 >= max(0.84, raw_baseline_cv_r2 + 0.05)`)
    2. Domain Monotonicity (`pred(age=28, smoker, bmi=35) - pred(age=28, nonsmoker, bmi=22.5) >= $15,000`)
    3. Finite Prediction Check (`all(np.isfinite)` across holdout)
    4. Quantile Interval Calibration (`0.75 <= empirical_coverage <= 0.85`, 95% binomial CI around 80% for `n=268`)
  - [x] **Block unsafe exports:** If any gate fails, log `ERROR`, mark `production_ready=False`, and raise an exception before overwriting production champion artifacts.
  - [x] Compute Subgroup Fairness Audit across `sex` and `region` (`mae`, `rmse`, `mean_bias`, `count`), guarding small/empty slices cleanly (`allow_nan=False`).
  - [x] Log every model run, nested tuning child run, dataset SHA-256, seed, parameters, metrics, `dbscan_kdistance.png`, `validation_report.json`, and `model_card.json` to `mlops/mlflow.db` + Model Registry, with graceful fallback error reporting in `get_mlops_summary()` when DB is missing or locked.
  - [x] Run qualitative behavioral monotonicity sanity check against the **16 public CDC BRFSS 2020 profiles** (`10 Alabama`, `6 Arizona`, no ground-truth `charges`) saving `data/real_verification/health_real_verified_predictions.csv` & `verification_summary.json`.
  - **Done Criteria:** Complete audit trail linking every reported presentation metric to exact MLflow Run IDs, code, and validation artifacts.

- [x] **4.5 Align Exploratory Notebook (`notebooks/01_health_insurance_sdg3.ipynb`)**
  - [x] Follow the 3-cell bootstrap rule (Cell 1 optional install, Cell 2 imports + global seeds, Cell 3 centralized constants/paths), Cell 4+ numbered section headers printed on line 1, execution step tracker, separated load vs process, explicit `gc.collect()` cleanup, and full metric parity with `src/`.
  - **Done Criteria:** Clean non-interactive notebook execution end-to-end with zero errors.

---

## Phase 5: Lightweight Local Simulation Backend & Modular Editorial UI

> **Scope alignment:** Keep serving architecture clean, fast, and lightweight for local demonstrations and automated testing without unnecessary distributed infrastructure.

- [x] **5.1 Local Simulation API (`src/api/`)**
  - [x] Harden `InsuranceRequest` in `src/api/schemas.py` (`extra="forbid"`, explicit `bool` rejection before numeric validation, finite float check, exact domain ranges `age 18..100`, `bmi 12.0..65.0`, `children 0..12`, canonical enum checks).
  - [x] Build thread-safe `ModelService` with FastAPI `lifespan` single-load caching and **safety-gate enforcement** (`503 Service Unavailable` if artifacts missing, corrupted, or any safety gate reports `passed == False`).
  - [x] Use synchronous `def` routes for CPU-bound inference (safe FastAPI threadpool execution), latency instrumentation, strict JSON serialization (`allow_nan=False`), security headers (`X-Content-Type-Options: nosniff`), and bounded request payload checks on:
    - `GET /api/health`
    - `GET /api/mlops/summary`
    - `GET /api/real-samples`
    - `POST /api/predict/insurance`
  - **Done Criteria:** Passes concurrent load bursts, malformed payload rejection (`422`), unsafe-model blocking (`503`), and clean health telemetry.

- [x] **5.2 Modular Accessible Editorial Web UI (`src/web/`)**
  - [x] Split UI scripts cleanly into focused modules (`src/web/js/api.js`, `state.js`, `sanitize.js`, `charts.js`, `simulatorView.js`, `mlopsView.js`, `main.js`) with CSS tokens supporting gallery neutral surfaces, clinical teal `#0B5C55`, amber/crimson semantic status + icons, `1px` hairlines, and `tabular-nums`.
  - [x] Protect interactive requests with `AbortController` + monotonic request ID guards to eliminate stale out-of-order async race updates.
  - [x] Render all dynamic text strictly via `textContent` / safe DOM builders (zero unsafe `innerHTML`), and display dedicated states for *Loading*, *Validation Field Errors (`422`)*, *Service Blocked (`503`)*, *Network Offline Retry*, *OOD Outlier Warning*, and *Zero-Savings Preventive Shield*.
  - [x] Keep non-causal associative disclaimer (*van Geloven et al., 2020*) permanently visible alongside every forecast & counterfactual comparison.
  - [x] Meet WCAG 2.2 AA floor (`4.5:1` text contrast, `3:1` focus rings, `>= 44x44px` tap targets, semantic tables/landmarks, `aria-live="polite"`, `Escape` closes trace drawer, `360px`–`1920px` + `200%` text zoom zero horizontal overflow, `prefers-reduced-motion`).
  - **Done Criteria:** Verified visually in live headless browser across desktop and mobile viewports with zero console/network errors.

---

## Phase 6: Verification, Cleanup & Push Governance

- [x] **6.1 Complete & Pass All Suites in `docs/QA_EDGE_CASE_TEST_CHECKLIST.md`**
  - [x] Author comprehensive automated tests (`tests/test_validation.py`, `tests/test_features.py`, `tests/test_safety_and_models.py`, `tests/test_api_and_resilience.py`) covering every subtle & adversarial edge case.
  - [x] Verify `pytest -v tests/` passes 100% cleanly after all edits.
- [x] **6.2 CI Workflow & Repository Push Hygiene**
  - [x] Ensure `.github/workflows/ci.yml` runs lean automated verification (`pip install -r requirements.txt` + `pytest -v tests/`).
  - [x] Confirm `.gitignore` excludes caches/logs/env secrets and no stray temp/test artifacts pollute git status.
  - [x] Commit using `Drewron0 <aaronhans0606@gmail.com>` with plain English sentence commit messages (NO `feat/` or `feat:`, NO `Co-authored-by` AI trailers) and push cleanly to `origin/main`.
