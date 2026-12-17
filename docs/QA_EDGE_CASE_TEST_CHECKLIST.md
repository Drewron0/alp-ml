# HealthCost Guard — QA & Adversarial Edge-Case Testing Checklist

> **Verification Mandate:** Every check below is designed to expose subtle, confusing, and real-world failure modes—NOT easy happy paths. No feature or release may be marked complete until all automated assertions, negative fault-injection checks, concurrency tests, and UI inspections pass with zero relaxed assertions.

---

## Suite A: Data Validation & Schema Attack Vectors

### A1. Python Type Traps & Malformed Numeric Inputs
- [x] **QA-A01 — Boolean-as-Integer Subclass Trap:** Pass `age=True`, `children=False`, or `bmi=True` to both `validate_training_dataframe`, `validate_inference_dataframe`, and `POST /api/predict/insurance`.
  - *Expected:* Explicitly **REJECTED** (`ValidationReport.passed == False` / HTTP `422`), never coerced silently to `1`, `0`, or `1.0` despite `isinstance(True, int) == True`.
- [x] **QA-A02 — Float-in-Integer Field Trap:** Pass fractional values in discrete integer fields (`age=34.5`, `children=1.9`, or `"age": "34.0"` vs `"34.7"`).
  - *Expected:* Non-whole numbers in `age` or `children` are rejected cleanly without silent truncation (`int(34.9) -> 34` is forbidden).
- [x] **QA-A03 — Non-Finite IEEE-754 & String Literals:** Test `float("nan")`, `float("inf")`, `float("-inf")`, `"NaN"`, `"Infinity"`, `"-inf"`, `"null"`, `None`, `""`, and whitespace-only `"   "` across `bmi`, `age`, `children`, and `charges`.
  - *Expected:* Rejected before preprocessing/inference; zero `NaN` values propagate into `numpy`/`sklearn`.
- [x] **QA-A04 — Locale Decimal & Scientific Confusion:** Submit `"bmi": "30,5"` (comma decimal), `"bmi": "1e309"` (overflow to inf), `"bmi": "-0.0"`, and numeric strings with embedded units (`"bmi": "30.5 kg/m2"`).
  - *Expected:* Comma decimals and unit strings are rejected cleanly with clear diagnostic messages rather than crashing or silently parsing garbage.

### A2. Razor Boundary Limits & Silent Clipping Prevention
- [x] **QA-A05 — Exact Boundary Inclusion vs Exclusion:** Verify exact boundaries across batch and API layers:
  - `age`: `17` (FAIL), `18` (PASS), `64` (PASS), `100` (PASS), `101` (FAIL)
  - `bmi`: `11.999` (FAIL), `12.0` (PASS), `24.999` (non-overweight), `25.0` (overweight), `29.999` (non-obese), `30.0` (obese), `65.0` (PASS), `65.001` (FAIL)
  - `children`: `-1` (FAIL), `0` (PASS), `12` (PASS), `13` (FAIL)
  - `charges`: `-500.0` (FAIL), `0.0` (FAIL), `0.01` (PASS)
- [x] **QA-A06 — Zero Silent Clipping Regression Check:** Feed a DataFrame containing `age=250` or `bmi=500.0` or `children=25` directly to the prediction/validation entry point.
  - *Expected:* **MUST FAIL** at the validation gate. Verify `InsuranceFeatureEngineer.transform()` / predictor does NOT silently clamp `250 -> 100` or `500 -> 65` to produce a deceptive prediction!

### A3. Categorical, Structural & Duplicate Traps
- [x] **QA-A07 — Case/Whitespace Normalization vs Garbage/Injection Strings:**
  - `"  YES  "`, `"Female"`, `" SouthEast "` -> canonicalized cleanly if permitted by policy, OR verify deterministic single policy across validator and API.
  - `"M"`, `"F"`, `"other"`, `"unknown"`, `"smoker"`, `"southeast " + "<script>alert(1)</script>"`, `"yes'; DROP TABLE users;--"` -> strictly **REJECTED** (`422` / `ValidationError`).
- [x] **QA-A08 — Duplicate & Near-Duplicate Leakage Traps:**
  - Verify real Kaggle duplicate pair (indices `195` & `581`) is caught, logged in `ValidationReport.duplicate_indices`, and deduplicated from `1,338` down to `1,337` before splitting.
  - Inject duplicate differing only by case/whitespace (`"YES "` vs `"yes"`) across two identical rows: confirm deduplication runs **after** canonical normalization so subtle formatting twins cannot split into train + test.
- [x] **QA-A09 — Corrupted CSV / Degenerate Dataset Shapes:**
  - Missing required column (`smoker` dropped) -> descriptive missing-column `ValidationError`.
  - Unexpected unknown extra column (`"secret_leak": ...`) -> flagged/rejected per strict schema policy, never silently fed to model.
  - Empty `0`-row CSV or tiny `< 40`-row CSV that would blow up `pd.qcut(y, q=4)` or `KFold(n_splits=5)` -> caught upfront by validator with clear minimum-sample error instead of cryptic `ValueError: Bin edges must be unique`.
  - Constant target column (`charges` identical for all rows causing `qcut` duplicate bin edges) -> caught cleanly without unhandled crash.

---

## Suite B: Zero-Leakage, Quantile & Mathematical Invariants

- [x] **QA-B01 — Scaling & Target Isolation Proof (Adversarial Outlier Injection):** Clone `X_train` and `X_test`; inject an extreme artificial shift (`bmi=65.0, charges=63000`) exclusively into `X_test`; inspect fitted `StandardScaler` means inside the champion pipeline.
  - *Expected:* Pipeline scaler `mean_` and `scale_` equal `X_train` statistics bit-for-bit and are **completely unaffected** by `X_test` extremes; SHA-256 row hashes of `X_train` and `X_test` have `0` overlap.
- [x] **QA-B02 — Unsupervised Target Blindness:** Inspect `phenotype_clusterer.joblib` pipeline steps and `cluster_cols`.
  - *Expected:* Strictly `["age", "bmi", "children", "is_smoker", "smoker_x_bmi"]` fit strictly on `X_train`; `charges` never enters clustering transforms.
- [x] **QA-B03 — Quantile Crossing Sweep Paradox (`200+` Boundary Profiles):** Run dense combinatorial grid prediction across `age in [18, 28, 45, 64, 85, 100]`, `bmi in [12.0, 18.4, 24.9, 25.0, 29.9, 30.0, 45.0, 65.0]`, `children in [0, 1, 5, 12]`, `smoker in ["no", "yes"]`, and all regions.
  - *Expected:* **100% of grid points** satisfy `0 < interval_low <= point_prediction <= interval_high` and `all(np.isfinite(...))` (zero crossing inversions, zero negative lower bounds even on `age=18, bmi=12.0`!).
- [x] **QA-B04 — Out-of-Distribution (OOD) / Extrapolation Detection:** Submit extreme valid combinations absent from Kaggle's historical `age 18-64, bmi 15.96-53.13, children 0-5` core (e.g., `age=98, bmi=63.5, children=11, smoker="yes"`).
  - *Expected:* Model returns finite positive prediction without crashing, AND DBSCAN/distance check triggers `is_density_outlier = True` / extrapolation notice.
- [x] **QA-B05 — Deterministic Training Reproducibility:** Execute the training pipeline twice from scratch with `RANDOM_STATE=42`.
  - *Expected:* Identical champion selection, identical `cv_rmse`, `test_rmse`, `test_mae`, `test_r2` (`abs_diff <= 1e-6`), identical `cluster_silhouette`, and identical sample inference outputs.
- [x] **QA-B06 — Caller DataFrame Immutability:** Pass a DataFrame `df_orig` (including mixed dtypes and custom index `[101, 202]`) to `InsuranceFeatureEngineer.transform()`, predictor, and `compute_insurance_counterfactuals()`.
  - *Expected:* `pd.testing.assert_frame_equal(df_after, df_orig)` succeeds — caller DataFrame values, index, and column order remain strictly untouched.
- [x] **QA-B07 — Counterfactual Non-Negativity & Consistency Edge Cases:** Test counterfactual output for (a) smoker at `bmi=21.0` (smoking cessation only), (b) non-smoker at `bmi=25.0` exact boundary (BMI normalization trigger!), (c) healthy 18yo non-smoker `bmi=21.0` (preventive protection shield), and (d) smoker at `bmi=45.0` (all 3 intervention cards).
  - *Expected:* Every returned cost `>= 0.0`, every `annual_savings >= 0.0`, `0 <= reduction_pct <= 100`, and associative non-causal disclaimer metadata always attached.

---

## Suite C: Safety Gates, Subgroup Fairness & External Benchmarks

- [x] **QA-C01 — Negative Fault-Injection Tests (Safety Gates MUST Fail When Poisoned):**
  - *Overfit Gate Trap:* Pass `train_r2=0.96, test_r2=0.86` (`gap=0.10 > 0.06`) -> Gate 1 **MUST FAIL**.
  - *Underfit Gate Trap:* Pass `train_r2=0.80, test_r2=0.79` (`gap=0.01 <= 0.06`, but `test_r2 < 0.84`) -> Gate 1 **MUST FAIL**.
  - *Monotonicity Violation Trap:* Supply mock constant predictor returning `$5000` for both smoker+obese and normal baseline -> Gate 2 (`delta >= $15,000`) **MUST FAIL**.
  - *Non-Finite Trap:* Supply mock predictor returning `np.inf` or `np.nan` in element `[5]` of a batch -> Gate 3 **MUST FAIL**.
  - *Bad Calibration Trap:* Supply artificially narrow intervals with `0.65` coverage (`< 0.75`) OR wide intervals with `0.90` coverage (`> 0.85`) -> Gate 4 (95% binomial CI `75%-85%`) **MUST FAIL**.
- [x] **QA-C02 — Subgroup Fairness Edge Cases (`ZeroDivision`, Missing Group, Extreme Bias):**
  - Run `regression_subgroup_audit` on a test slice containing a single-sample region (`count == 1`) and exact zero-error group.
  - *Expected:* Valid numeric `mae`, `rmse`, `mean_bias` with zero `ZeroDivisionError` and strict `json.dumps(..., allow_nan=False)` pass.
- [x] **QA-C03 — External CDC BRFSS 2020 Qualitative Sanity Check Resilience:**
  - Verify all 16 `CDC BRFSS 2020` profiles (`10 Alabama`, `6 Arizona`, no ground-truth `charges`) load cleanly through the same `DataValidator` inference gate without errors.
  - Verify monotonic group behavior across real profiles (elevated-risk smoker cohorts score sharply higher than non-smoker preventive baselines).
  - Simulate corrupt/missing cached JSON during verification run -> clean structured error diagnostic without crashing the API runtime.

---

## Suite D: MLOps (`MLflow`), Artifact Integrity & Concurrency

- [x] **QA-D01 — Clean-Slate vs Missing MLflow DB:** Remove/point to a fresh non-existent `mlops/mlflow.db` path and call `get_mlops_summary()` or run pipeline.
  - *Expected:* Auto-creates schema cleanly (`experiments: []` on fresh UI query without `500`), and logs complete new run when trained.
- [x] **QA-D02 — Corrupted / Locked SQLite MLflow DB Degradation:** Replace test temp `mlflow.db` with invalid bytes or simulate SQLite read failure while calling `GET /api/mlops/summary`.
  - *Expected:* API catches exception cleanly and returns structured degraded status/diagnostic (`status: "degraded"`) instead of leaking raw SQLite stack traces or HTTP `500`.
- [x] **QA-D03 — Gate-Blocked / Tampered Model Startup Enforcement:** Flip any gate `"passed": false` in a staged `model_card.json` OR delete `quantile_p10.joblib`, then hit `/api/health` and `/api/predict/insurance`.
  - *Expected:* Startup/readiness refuses to claim healthy `"ok"` and `/api/predict/insurance` responds **`503 Service Unavailable`** blocking unsafe predictions!
- [x] **QA-D04 — High-Concurrency Thread Safety Burst:** Dispatch 25+ concurrent `POST /api/predict/insurance` requests across alternating high-risk (`smoker=yes, bmi=39`) and low-risk (`smoker=no, bmi=21`) profiles simultaneously via threads/async clients.
  - *Expected:* Zero exceptions, zero cross-request prediction bleed (every low-risk request gets low cost, every high-risk gets high cost, every quantile invariant intact).

---

## Suite E: API Contract, JSON Serialization & Security Tests

- [x] **QA-E01 — Strict Payload Rejection (`extra="forbid"`, Wrong Verbs & Content-Types):**
  - Unknown field `{"age": 30, ..., "debug_override": 1}` -> HTTP `422`.
  - Wrong method `GET /api/predict/insurance` -> HTTP `405`.
  - Non-JSON body `text/plain` or truncated JSON `{ "age": 30` -> HTTP `422`.
  - Oversized JSON payload (`> 64 KB` garbage padding) -> rejected with `413`/`422`, never causes OOM.
- [x] **QA-E02 — Strict JSON Compliance (`allow_nan=False`):** Parse every response from `/api/health`, `/api/mlops/summary`, `/api/real-samples`, and `/api/predict/insurance` rejecting non-standard JSON tokens (`NaN`, `Infinity`).
- [x] **QA-E03 — Security Headers & Injection Neutralization:**
  - Verify responses include safe content headers (`X-Content-Type-Options: nosniff`).
  - Submit XSS/script strings (`"<img src=x onerror=alert(1)>"`) in categorical fields -> rejected cleanly at `422` without echoing raw executable HTML into any served response.

---

## Suite F: Frontend Modular UI, Race Conditions & Accessibility

- [x] **QA-F01 — Rapid-Click / Async Out-of-Order Race Guard:** Trigger `"Run simulation"` on low-risk Profile A, immediately change to high-risk Profile B and re-submit while delaying Profile A response artificially (via route interception).
  - *Expected:* Slow delayed response A is aborted/discarded by `AbortController` / request sequence check; final UI reflects **only Profile B**!
- [x] **QA-F02 — Offline, `422`, `503` & Timeout Recovery States:** Simulate API returning `422` field error, `503` safety-gate block, and network offline failure.
  - *Expected:* Clear accessible alert guides the user on what failed and offers retry without leaving stuck loading spinners or wiping form values.
- [x] **QA-F03 — Extreme Value & Edge Formatting:**
  - Test UI rendering with healthy baseline (`savings == 0` / preventive buffer mode), extreme `OOD` outlier badge visible simultaneously with cohort pill, very small `0.0%` weights (`sex`, `region`) without collapsing bar text overlap, and extreme USD figures (`$999,999.00`) without breaking `tabular-nums` alignment or container widths.
- [x] **QA-F04 — Responsive Viewports & 200% Text Zoom:** Inspect live rendered DOM at `360x800` (small mobile), `390x844` (standard mobile), `768x1024` (tablet), `1280x800` (laptop), `1920x1080` (desktop), and **200% browser zoom**.
  - *Expected:* `document.documentElement.scrollWidth <= window.innerWidth` across all viewports; zero clipped controls or overlapping docks.
- [x] **QA-F05 — Keyboard-Only Navigation, Focus & Screen Reader Semantics:**
  - Verify full `Tab` / `Shift+Tab` progression through every input, real-profile loader, drawer toggle, and simulator button with visible `>= 3:1` focus rings; verify `Escape` closes the `Signal Trace` drawer; verify `>= 44x44px` tap targets, explicit `<label for>`, `<th scope="col">` table headers, `aria-live="polite"` forecast announcement, and icon+text non-color badges.
- [x] **QA-F06 — Permanent Non-Causal Disclaimer Audit:** Verify initial and post-prediction states both display the clear observational (non-causal) statement (*van Geloven et al., 2020*) without requiring collapsed accordion clicks.
- [x] **QA-F07 — Zero Browser Console / Network Errors:** During full E2E walkthrough across simulation, counterfactuals, MLOps registry modal/panel, and real CDC/WHO cohorts, confirm `console.error == 0` and failed network asset fetches (`>= 400`, excluding intentional negative API test) `== 0`.

---

## Suite G: Code Quality, Modularity & Git Governance

- [x] **QA-G01 — Static & Hygiene Audit:** Confirm zero bare `print()` calls inside `src/`, zero inline comments or internally numbered comments, strict type annotations on all functions, zero silent `.clip()` coercion inside preprocessing, zero unescaped `innerHTML` sinks in `src/web/`, and passing `pytest -v tests/`.
- [x] **QA-G02 — Git Governance Audit:** Confirm `.gitignore` keeps temporary files/caches out of git, commit author is `Drewron0 <aaronhans0606@gmail.com>`, and `git log` contains plain English commit sentences without `feat/xx`, `feat:`, `fix:`, or AI `Co-authored-by` trailers.
