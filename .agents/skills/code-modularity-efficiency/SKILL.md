---
name: code-modularity-efficiency
description: >-
  Enforce clean modular architecture, strict typing, fail-fast data validation,
  reproducible logging, XSS/SSRF-safe handlers, and compact notebook structure
  for the HealthCost Guard ML prototype and production evolution.
---

# Code Modularity, Efficiency & Engineering Standards

Synthesized from the project's existing MLflow/pipeline architecture, Python/FastAPI + Pandera modular standards, and the developer's strict engineering conventions (`Coding AI Prompt.txt` + `14 - MLOps.pptx.pdf`).

## 1. Layered Modular Directory Architecture

Never stack validation, feature engineering, training, API routing, and UI rendering in monolithic files:

```text
src/
├── config.py                  # Centralized constants, clinical thresholds, bounds, seeds
├── validation/
│   └── insurance_validator.py # Schema, dtype, bool-trap, finite, duplicate, and domain gates
├── features/
│   └── insurance_features.py  # Pure stateless fit-free feature transformer + counterfactuals
├── models/
│   ├── trainer.py             # Split, 5-fold CV, 8-model tournament, P10-P90 quantiles + monotonic guard
│   ├── clusterer.py           # K-Means (k=4) + DBSCAN (eps=0.95, min_samples=12) OOD check
│   └── predictor.py           # Thread-safe inference service + artifact/safety-gate readiness guard
├── common/
│   ├── mlflow_utils.py        # Reproducible SQLite MLflow logging & graceful fallback summary
│   └── safety.py              # 4 automated safety gates + subgroup fairness audit
├── api/                       # Lightweight local FastAPI server (Pydantic schemas, router, telemetry)
└── web/                       # Modular UI layers (api client, state, sanitizer, charts, inspector)
```

## 2. Coding, Commenting & Git Hygiene Rules

1. **English-Only Code Artifacts**: All code identifiers, docstrings, comments, log messages, and tests MUST be written in English.
2. **Comment Discipline**: Place concise single-line (`#` or `//`) comments ONLY at the top of major logical sections explaining *what the block accomplishes*. **Never** add inline trailing comments, **never** number comments internally, and use `TODO: <description>` when flagging intentional follow-up work.
3. **Strict Typing & Zero Magic Constants**: Annotate every function signature (`from __future__ import annotations`, full parameter and return types). Extract every numerical cutoff (`25.0`, `30.0`, `0.20`, `42`, `0.06`, `0.84`, `15000.0`, `0.95`, `12`) into `src/config.py`.
4. **Structured Logging over `print`**: Use Python `logging.getLogger(__name__)` (`INFO`, `WARNING`, `ERROR`) in all `src/` modules. Reserve stdout summaries strictly for CLI entry points (`if __name__ == "__main__":`) and notebook cells.
5. **Fail-Fast & Exception Hygiene**: Validate schemas, types (`isinstance(val, bool)` rejected before `int`/`float` checks), finite numbers, and file existence at function boundaries before allocating large arrays or calling models. Wrap I/O, SQLite/MLflow, and external HTTP calls in targeted `try/except` blocks with explicit diagnostic errors.
6. **Git Commit & Author Rules**:
   - Commit under `Drewron0 <aaronhans0606@gmail.com>` only; **never** add AI `Co-authored-by` trailers.
   - Write plain descriptive English sentence commit messages and branch names; **never** use conventional-commit prefixes like `feat:`, `feat/`, `fix/`, or `chore/`.

## 3. Data Validation & Efficiency Standards

1. **Deduplicate & Validate Before Splitting**: Never rely on silent `.clip()` coercion inside preprocessing transformers to hide corrupt data. Reject invalid batches/inputs at `DataValidator` first, log exact dropped duplicate indices (`195` & `581` in Kaggle `insurance.csv`), and verify zero train/test row-hash overlap.
2. **Quantile Non-Crossing Guarantee**: Independently trained `P10` and `P90` quantile estimators can cross on edge inputs. Enforce ordered `[low, point, high]` bounds via monotonic sorting/isotonic clamp and verify `low > 0` across extreme grid combinations.
3. **Notebook Structure Contract**:
   - Cells 1–3: Library setup (optional), imports + global random seeds, centralized paths/constants.
   - Cell 4+: Explicit numeric section headers printed on line 1, execution-order prerequisites, separated loading vs processing, concise diagnostic outputs, and explicit cleanup (`gc.collect()`) after heavy cells.

## 4. Modular Frontend Engineering Rules

- Split JavaScript into focused modules (`api.js`, `state.js`, `sanitize.js`, `components/`, `charts.js`) instead of one giant script.
- Cancel stale in-flight requests with `AbortController` and ignore out-of-order responses using monotonic request sequence IDs.
- Render all server/external strings via `textContent` or escaping helpers; never inject dynamic strings into `innerHTML`.
