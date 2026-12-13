---
name: sdg-mlops-standards
description: >-
  Enforce zero-leakage modeling, SDG alignment, multi-paradigm course algorithm coverage,
  adversarial/fairness safety gates, and MLflow + FastAPI + Docker MLOps standards across
  all notebooks and production pipelines in this repository.
---

# SDG ML & MLOps Engineering Standards

## 1. Modeling & Analytical Depth (Aligned with Sem 5 ML Curriculum)

Every project notebook MUST connect technical depth to UN Sustainable Development Goals (SDGs):
- **Insurance (`01_health_insurance_sdg3.ipynb`)**: SDG 3 (Target 3.4 NCD prevention) & SDG 1/3.8 (catastrophic health expense protection).
  - Include OLS baseline, Polynomial + Ridge/Lasso regularization, Log-Target transformation with Duan's smearing correction, Random Forest, XGBoost, LightGBM, CatBoost, MLPRegressor (ANN), Quantile Gradient Boosting (10th/50th/90th uncertainty intervals), K-Means + DBSCAN patient risk phenotypes, and lifestyle intervention counterfactuals (`smoker x obese` non-linear synergy).
- **Student Performance (`02_student_performance_sdg4.ipynb`)**: SDG 4 (Targets 4.1 & 4.5 equitable quality education) & SDG 10.
  - Handle missing values strictly inside `ColumnTransformer` pipelines, detect anomalies (`Exam_Score == 101`) with Isolation Forest/DBSCAN, train both Regression (`Exam_Score`) and At-Risk Classification (Logistic Regression, pruned Decision Tree, RBF SVM, Random Forest, XGBoost, LightGBM, CatBoost, MLP) with Recall/F2 threshold tuning, and segment SDG-4 equity personas via K-Means + PCA (Silhouette + Davies-Bouldin validation).
- **Phishing Website (`03_phishing_detection_sdg9_16.ipynb`)**: SDG 9 (resilient digital infrastructure) & SDG 16 (combating cybercrime).
  - Explicitly verify label convention (`1 = Legitimate`, `0 = Phishing` in PhiUSIIL).
  - Run a **Leakage & Shortcut Audit**: drop ID columns (`FILENAME`, `URL`, `Domain`, `Title`), use `GroupShuffleSplit` / `GroupKFold` by domain, compare Full Benchmark vs **Zero-Leakage Live URL+DOM Production Model** (without proprietary `URLSimilarityIndex`) vs **URL-Only Lexical Fallback** vs **Unsupervised Zero-Day Anomaly Detector** (`IsolationForest`), and run adversarial URL perturbation tests (`https://www.` spoofing & length padding).

## 2. Mandatory Model Safety & Sanity Gates

Every trained model pipeline MUST pass automated verification before export:
1. **Leakage Check**: All scalers, imputers, encoders, and TLD frequency tables fit strictly on training folds.
2. **Generalization Gap Check**: Log Train vs CV vs Holdout Test metrics to verify no severe overfitting.
3. **Invariant / Monotonicity Check**: Verify domain invariants (e.g., smoker+obese insurance cost > non-smoker normal BMI; higher attendance + prior score improves student forecast; obfuscated IP URL raises phishing risk).
4. **Calibration / Uncertainty Check**: Quantile interval coverage (~80% for P10–P90) or Brier score / calibration curve for classifiers.
5. **Subgroup Fairness Audit**: Report residuals / F1 across demographic or protocol slices (`sex`/`region`, `Gender`/`Family_Income`, `IsHTTPS`/`TLD`).

## 3. MLOps & Real-Data Verification Standards

- Track all candidate experiments and register production champion models in **MLflow** (`mlruns` / SQLite backend) with exact parameters, metrics, and signatures.
- Export lightweight, versioned `joblib` pipelines + JSON model cards (`models/<domain>/`) for sub-50ms FastAPI serving.
- Never allow raw SSRF in live URL scanners: validate schemes (`http`/`https`), resolve hostnames, and block loopback/private/link-local IPs before fetching HTML.
- Verify every champion model against **real external scraped/fetched datasets** saved under `data/real_verification/`.
