# Research Notes: ML Criteria, SDG Framing, Dataset Audits & Awwwards UI

## 1. Course Curriculum & ALP Rubric Alignment
Source: `c:\Users\ASUS\Documents\College\Sem_5\ML\Materi\RPS_IMT01306601_2026-1` & `ALP Proposal 2026.pdf`
- **Core Methods Covered**:
  - Module 1 (Weeks 1-4): Linear & Non-linear Regression (Polynomial, Regularization), Time Series.
  - Module 2 (Weeks 5-8): Classification, Decision Trees (Information Gain, Gini, Pruning), Random Forest (OOB), XGBoost (regularized boosting), Logistic Regression, SVM (Linear & RBF Kernel Trick).
  - Module 3 (Weeks 9-12): ANN / MLP (ReLU, Gradient Descent), Unsupervised Learning (MinMax/Standard/Robust Scaling, PCA), Clustering (K-Means, DBSCAN, Silhouette & Davies-Bouldin Index), Anomaly Detection.
  - Module 4 (Weeks 13-16 ALP): ML Pipelines, MLOps (MLflow Tracking & Registry, Docker Containerization, REST API Inference & Interactive App).
- **Highest Rubric Tier (85-100)**:
  - Correct problem understanding with empirical evidence & justification (25%).
  - Complete dataset EDA incorporated directly into model & feature selection (25%).
  - Comprehensive evaluation + clear MLOps implementation & deployment (50%).

## 2. Dataset Deep Audits & SDG Opportunities

### A. Medical Cost Personal Dataset (`mirichoi0218/insurance`)
- **Profile**: 1,338 rows x 7 columns (`age`, `sex`, `bmi`, `children`, `smoker`, `region`, `charges`); 0 nulls; 1 exact duplicate (rows 195 & 581: age 19, male, bmi 30.59, northwest, $1,639.56).
- **Key Structural Dynamics**:
  - Right-skewed bimodal/trimodal target ($1,122 to $63,770; median $9,382 vs mean $13,270).
  - Strong non-linear synergy: non-smokers average ~$7,977 (BMI < 30) and ~$8,843 (BMI >= 30); smokers jump from ~$21,363 (BMI < 30) to **$41,558** (BMI >= 30).
- **SDG Mapping**: **SDG 3 (Target 3.4: Reduce premature NCD mortality)** & **SDG 1 / 3.8 (Financial risk protection against catastrophic health costs)**.
- **Real External Verification**: CDC BRFSS Obesity & Weight Status API (`data.cdc.gov/resource/hn4x-zwk7.json`), WHO GHO Adult Tobacco & BMI APIs, and World Bank Out-of-Pocket Health Expenditure (`SH.XPD.OOPC.CH.ZS`).

### B. Student Performance Factors (`lainguyn123/student-performance-factors`)
- **Profile**: 6,607 rows x 20 columns; missing values in `Teacher_Quality` (78), `Parental_Education_Level` (90), `Distance_from_Home` (67).
- **Data Quality Catch**: Row `1525` has `Exam_Score = 101` (out-of-bounds score > 100!). Low-score tail (`<= 57`) concentrates heavily in `Access_to_Resources = Low`, low `Attendance`, and low `Hours_Studied`.
- **SDG Mapping**: **SDG 4 (Targets 4.1 & 4.5: Equitable quality education & elimination of socioeconomic disparities)** & **SDG 10**.
- **Real External Verification**: UCI Machine Learning Repository Dataset 320 (*Student Performance*, Paulo Cortez, `student-mat.csv` 395 rows & `student-por.csv` 649 rows) mapped via documented schema crosswalk + World Bank SDG 4 completion indicators.

### C. PhiUSIIL Phishing URL Website (`archive.ics.uci.edu/dataset/967`)
- **Profile**: 235,795 rows x 56 columns; 0 nulls; **Label semantics verified**: `label = 1` is Legitimate (134,850 rows) and `label = 0` is Phishing (100,945 rows).
- **Critical Data Leakage & Shortcut Audit**:
  - Direct string identifiers (`FILENAME`, `URL`, `Domain`, `Title`) must be excluded.
  - `URLSimilarityIndex` has mean `100.0` for legitimate samples vs `49.6` for phishing — creating a trivial dataset-specific shortcut that cannot be faithfully reproduced on arbitrary open-web URLs without PhiUSIIL's private corpus.
  - `IsHTTPS` has mean `1.000` for ALL legitimate samples vs `0.492` for phishing. Naive models over-rely on `IsHTTPS == 1`, failing against modern HTTPS phishing hosted on `pages.dev`, `vercel.app`, or `firebaseapp.com` (verified directly in today's live OpenPhish feed!).
- **Solution**: Train & audit (1) Full Benchmark, (2) **Zero-Leakage Live URL+DOM Production Model** (46 computable live features excluding `URLSimilarityIndex`, using `GroupShuffleSplit` by root domain!), (3) **URL-Only Fallback Model** (pure lexical features when live HTML fetch is blocked/offline), and (4) **Unsupervised Zero-Day Isolation Forest**.
- **SDG Mapping**: **SDG 9 (Resilient Digital Infrastructure)** & **SDG 16 (Combating Cybercrime & Online Fraud)**.

## 3. Awwwards UI Design Research (`awwwards.com/websites/`)
- **Evaluation Rubric**: Design (40%), Usability (30%), Creativity (20%), Content (10%).
- **Inspected SOTD Winners**:
  - *Polpharma Biologics* (7.36 SOTD): Clinical mint + deep teal 2-color restraint on stone `#F3F3F3`, tight grotesque display typography, clean metadata row, zero visual clutter.
  - *Ethiack* (7.33 SOTD): Deep teal-obsidian `#112529` dark security telemetry canvas, neon-mint highlight contrast, and collapsible monospace `Console.log` live telemetry sidebar.
  - *premotio* (7.67 SOTD, 9.20 Animations): Light Swiss typography clarity paired with high-contrast 2-column highlight blocks and floating bottom navigation dock.
  - *Awwwards Score Breakdown Component*: Proportional horizontal bar where column widths reflect actual percentage weights (`40% | 30% | 20% | 10%`), separated by vertical dotted hairlines with tabular numerals.
