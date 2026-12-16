---
name: healthcost-ui-system
description: >-
  Editorial UI architecture, WCAG 2.2 AA accessibility, tabular telemetry, and
  interactive stress-test standards tailored specifically for HealthCost Guard.
---

# HealthCost Guard UI & Accessibility System

Tailored from editorial gallery principles (`awwwards-design-principles`, `awwwards-ml-ui`, `frontend-design`) and WCAG 2.2 AA dashboard benchmarks for the HealthCost Guard local simulation web interface.

## 1. Visual System & Editorial Layout

- **Gallery Surface & Color Restraint (90 / 9 / 1 Budget)**:
  - Canvas `#F4F4F2`, primary workspace `#FFFFFF`, primary ink `#14171A`, secondary ink `#5A626A`, hairline borders `#D8DAD6`.
  - Primary clinical teal accent `#0B5C55` for actionable controls and healthy protection ranges; amber `#B45309` for elevated NCD warnings; crimson `#BE123C` for critical risk thresholds (`BMI >= 30` + smoker) and validation/safety failures.
- **Typography & Tabular Discipline**:
  - Clean sans display + body with relative `rem`/`em` scale (supports up to 200% browser zoom cleanly).
  - Monospace tabular numerals (`font-variant-numeric: tabular-nums`) on all USD figures, `P10-P90` prediction bands, cluster centroids, model `RMSE`/`MAE`/`R^2` metrics, and latency indicators.
- **Non-Color Indicators**: Every status pill (`Critical Synergy`, `OOD Outlier Warning`, `Safety Gate Passed`) pairs color with an icon + explicit text label.

## 2. Core Functional Views (Scoped to Proposal ML v1)

1. **Interactive Risk & Counterfactual Simulator**:
   - Six clean validated inputs (`age`, `sex`, `bmi`, `children`, `smoker`, `region`) with inline validation hints, `>= 44x44px` hit targets, and quick-load buttons for the 16 verified external CDC/WHO/World Bank cohorts.
   - Displays point prediction (`USD/yr`), **80% Quantile Prediction Interval (`[P10, P90]`)**, K-Means risk cohort badge, DBSCAN/OOD alert badge (when profile exceeds convex density norm), and normalized feature attribution proportional bar.
   - Interactive counterfactual comparison (e.g., tobacco cessation or BMI optimization toward WHO normal `< 25`), always accompanied by a **permanently visible non-causal observational disclaimer** (*van Geloven et al., 2020*).
2. **MLOps & Audit Drawer (`Signal Trace` & Model Registry)**:
   - Displays all **8 regression models** (`OLS`, `Polynomial Ridge`, `SVR RBF LogTarget`, `RandomForest`, `XGBoost`, `LightGBM`, `CatBoost`, `MLP`), highlighting the active CV-RMSE champion.
   - Displays the **4 Safety Gates** pass/fail status, **Data Validation Report** (`1,338 -> 1,337` dedup & schema rules), **Subgroup Fairness Audit** (`sex` & `region` residual slices), `K-Means` (`Silhouette`, `DBI`) + `DBSCAN` stats, and MLflow Run IDs.

## 3. Interaction, Resilience & Edge-Case Floor

- **Async Race Safety**: Disable stale buttons subtly while keeping inputs responsive; cancel superseded requests via `AbortController` and discard late-arriving responses cleanly.
- **Explicit States**: Render distinct accessible UI states for *Loading (skeleton without CLS jump)*, *Field Validation Error (`422`)*, *Model Unavailable / Gate Blocked (`503`)*, *Offline / Timeout Retry*, and *Empty State*.
- **Accessibility & Responsive Floor**:
  - Semantic `<header>`, `<main>`, `<section>`, `<table>` (`<th scope="col">`), `<label for="...">` on every field.
  - Full `Tab` / `Shift+Tab` / `Escape` navigation without keyboard traps, visible `>= 3:1` focus rings, `aria-live="polite"` around prediction output, `360px` to `1920px` responsive reflow (`scrollWidth <= clientWidth`), and `prefers-reduced-motion: reduce`.
