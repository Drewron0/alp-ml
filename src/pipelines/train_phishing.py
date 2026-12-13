from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.calibration import calibration_curve
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.common.mlflow_utils import log_experiment_run
from src.common.safety import check_generalization_gap, check_no_nan_inf
from src.features.phishing_extractor import (
    PROD_URL_DOM_FEATURES,
    URL_DEALIASED_FEATURES,
    build_phiusiil_feature_frame,
    extract_root_domain,
    fit_tld_prior_map,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_CSV = REPO_ROOT / "data" / "raw" / "phishing" / "phiusiil_phishing_url.csv"
DATA_GZ = REPO_ROOT / "data" / "raw" / "phishing" / "phiusiil_phishing_url.csv.gz"
MODEL_DIR = REPO_ROOT / "models" / "phishing"


def load_phiusiil_dataset() -> pd.DataFrame:
    if DATA_CSV.exists():
        return pd.read_csv(DATA_CSV)
    if DATA_GZ.exists():
        return pd.read_csv(DATA_GZ, compression="gzip")
    raise FileNotFoundError("PhiUSIIL dataset not found under data/raw/phishing/.")


def _eval_binary(y_true: np.ndarray, prob_legit: np.ndarray, thresh: float = 0.5) -> dict[str, float]:
    # In PhiUSIIL: 1 = Legitimate, 0 = Phishing. We report both overall AUC/Acc and Phishing-class F1/Recall!
    pred_legit = (prob_legit >= thresh).astype(int)
    y_phish = 1 - y_true
    prob_phish = 1.0 - prob_legit
    pred_phish = 1 - pred_legit
    return {
        "accuracy": round(float(accuracy_score(y_true, pred_legit)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, prob_legit)), 5),
        "phish_precision": round(float(precision_score(y_phish, pred_phish, zero_division=0)), 4),
        "phish_recall": round(float(recall_score(y_phish, pred_phish, zero_division=0)), 4),
        "phish_f1": round(float(f1_score(y_phish, pred_phish, zero_division=0)), 4),
        "brier": round(float(brier_score_loss(y_phish, prob_phish)), 5),
    }


def run_phishing_pipeline(log_mlflow: bool = True) -> dict[str, Any]:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = load_phiusiil_dataset()

    # Label semantics check: 1 = Legitimate, 0 = Phishing
    y = df["label"].astype(int).values
    groups = df["URL"].map(extract_root_domain)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(gss.split(df, y, groups=groups))

    df_tr = df.iloc[train_idx].reset_index(drop=True)
    df_te = df.iloc[test_idx].reset_index(drop=True)
    y_tr = y[train_idx]
    y_te = y[test_idx]

    # Fit TLD Legit Prior strictly on training split (zero leakage!)
    tld_prior_map, default_prior = fit_tld_prior_map(df_tr["URL"], pd.Series(y_tr), smoothing=25.0)

    X_tr_all = build_phiusiil_feature_frame(df_tr, tld_prior_map=tld_prior_map, default_prior=default_prior)
    X_te_all = build_phiusiil_feature_frame(df_te, tld_prior_map=tld_prior_map, default_prior=default_prior)

    X_tr_dom = X_tr_all[PROD_URL_DOM_FEATURES]
    X_te_dom = X_te_all[PROD_URL_DOM_FEATURES]
    X_tr_url = X_tr_all[URL_DEALIASED_FEATURES]
    X_te_url = X_te_all[URL_DEALIASED_FEATURES]

    # ------------------------------------------------------------------
    # 1. Zero-Artifact URL + DOM Model Benchmarking (Domain-Group Split)
    # ------------------------------------------------------------------
    candidates: dict[str, tuple[Any, dict[str, Any], bool]] = {
        "LogisticRegression": (
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=600, C=1.0, random_state=42))]),
            {"family": "logistic"},
            False,
        ),
        "DecisionTree_Pruned": (
            DecisionTreeClassifier(max_depth=12, min_samples_leaf=20, ccp_alpha=0.0002, random_state=42),
            {"family": "decision_tree", "max_depth": 12},
            False,
        ),
        "SVC_RBF_15k": (
            Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", C=2.0, probability=True, random_state=42))]),
            {"family": "svm", "train_subset": 15000},
            True,
        ),
        "RandomForest": (
            RandomForestClassifier(n_estimators=120, max_depth=18, min_samples_leaf=4, random_state=42, n_jobs=-1),
            {"family": "random_forest", "n_estimators": 120},
            False,
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=220, max_depth=6, learning_rate=0.08, subsample=0.85,
                colsample_bytree=0.85, tree_method="hist", random_state=42, n_jobs=-1, eval_metric="logloss"
            ),
            {"family": "xgboost", "n_estimators": 220, "max_depth": 6},
            False,
        ),
        "LightGBM": (
            LGBMClassifier(
                n_estimators=240, max_depth=8, num_leaves=31, learning_rate=0.07,
                subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1, verbose=-1
            ),
            {"family": "lightgbm", "n_estimators": 240, "num_leaves": 31},
            False,
        ),
        "CatBoost": (
            CatBoostClassifier(iterations=300, depth=6, learning_rate=0.08, random_seed=42, verbose=0),
            {"family": "catboost", "iterations": 300, "depth": 6},
            False,
        ),
        "MLP_NeuralNet": (
            Pipeline([("scaler", StandardScaler()), ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=60, early_stopping=True, random_state=42))]),
            {"family": "ann", "hidden": "(64,32)"},
            False,
        ),
    }

    rng = np.random.RandomState(42)
    svm_idx = rng.choice(len(X_tr_dom), size=15000, replace=False)
    leaderboard = []
    fitted_dom: dict[str, Any] = {}

    for name, (model, params, use_subset) in candidates.items():
        if use_subset:
            model.fit(X_tr_dom.iloc[svm_idx], y_tr[svm_idx])
            tr_prob = model.predict_proba(X_tr_dom.iloc[svm_idx])[:, 1]
            tr_acc = float(accuracy_score(y_tr[svm_idx], (tr_prob >= 0.5).astype(int)))
        else:
            model.fit(X_tr_dom, y_tr)
            tr_prob = model.predict_proba(X_tr_dom)[:, 1]
            tr_acc = float(accuracy_score(y_tr, (tr_prob >= 0.5).astype(int)))

        te_prob = model.predict_proba(X_te_dom)[:, 1]
        m = _eval_binary(y_te, te_prob)
        m["train_accuracy"] = round(tr_acc, 4)

        # HTTPS-only phishing stress slice (where naive IsHTTPS models struggle!)
        https_mask = (df_te["IsHTTPS"].values == 1)
        m_https = _eval_binary(y_te[https_mask], te_prob[https_mask])
        m["https_slice_acc"] = m_https["accuracy"]
        m["https_slice_phish_recall"] = m_https["phish_recall"]

        fitted_dom[name] = model
        leaderboard.append({"model": name, **m})

        if log_mlflow:
            log_experiment_run(
                experiment_name="sdg9_16_phishing_detection",
                run_name=f"DOM_{name}",
                params={"feature_set": "zero_artifact_url_dom", **params},
                metrics=m,
                tags={"sdg": "SDG9_SDG16"},
            )

    leaderboard.sort(key=lambda r: (r["phish_f1"], r["roc_auc"]), reverse=True)
    champ_name = leaderboard[0]["model"]
    champ_dom = fitted_dom[champ_name]

    # ------------------------------------------------------------------
    # 2. De-Biased URL-Only Fallback Model (For Unreachable/Blocked Sites)
    # ------------------------------------------------------------------
    url_fallback = LGBMClassifier(
        n_estimators=220, max_depth=7, num_leaves=31, learning_rate=0.06,
        subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1, verbose=-1
    )
    url_fallback.fit(X_tr_url, y_tr)
    url_te_prob = url_fallback.predict_proba(X_te_url)[:, 1]
    url_metrics = _eval_binary(y_te, url_te_prob)
    if log_mlflow:
        log_experiment_run(
            experiment_name="sdg9_16_phishing_detection",
            run_name="URL_ONLY_FALLBACK_LightGBM",
            params={"feature_set": "debiased_url_only", "n_features": len(URL_DEALIASED_FEATURES)},
            metrics=url_metrics,
            tags={"sdg": "SDG9_SDG16", "role": "fallback"},
        )

    # ------------------------------------------------------------------
    # 3. Unsupervised Zero-Day Anomaly Detector (Fit ONLY on Legitimate)
    # ------------------------------------------------------------------
    legit_tr = X_tr_dom[y_tr == 1]
    iso_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("iso", IsolationForest(n_estimators=150, contamination=0.03, random_state=42, n_jobs=-1)),
    ])
    iso_pipe.fit(legit_tr)
    iso_scores_te = iso_pipe.decision_function(X_te_dom)
    iso_phish_flag_rate = float(np.mean(iso_scores_te[y_te == 0] < 0))
    iso_legit_fp_rate = float(np.mean(iso_scores_te[y_te == 1] < 0))

    # ------------------------------------------------------------------
    # 4. Leakage / Artifact Ablation Comparison (for Model Card & Audit)
    # ------------------------------------------------------------------
    leak_cols = [c for c in df_tr.columns if c not in ("FILENAME", "URL", "Domain", "Title", "TLD", "label")]
    leak_clf = LGBMClassifier(n_estimators=120, random_state=42, n_jobs=-1, verbose=-1)
    leak_clf.fit(df_tr[leak_cols], y_tr)
    leak_prob = leak_clf.predict_proba(df_te[leak_cols])[:, 1]
    leak_metrics = _eval_binary(y_te, leak_prob)

    # Feature importance weights for Awwwards proportional attribution strip
    inner = champ_dom.named_steps["clf"] if hasattr(champ_dom, "named_steps") else champ_dom
    if hasattr(inner, "feature_importances_"):
        raw_imp = np.asarray(inner.feature_importances_, dtype=float)
    elif hasattr(inner, "coef_"):
        raw_imp = np.abs(np.asarray(inner.coef_, dtype=float)).ravel()
    else:
        raw_imp = np.ones(len(PROD_URL_DOM_FEATURES), dtype=float)
    total_imp = max(1e-9, float(raw_imp.sum()))
    feature_weights = [
        {"feature": f, "weight_pct": round(float(v) / total_imp * 100.0, 2)}
        for f, v in sorted(zip(PROD_URL_DOM_FEATURES, raw_imp), key=lambda kv: kv[1], reverse=True)[:10]
    ]

    # Calibration curve points (5 bins)
    prob_phish_te = 1.0 - champ_dom.predict_proba(X_te_dom)[:, 1]
    frac_pos, mean_pred = calibration_curve(1 - y_te, prob_phish_te, n_bins=5)

    # Safety & Verification Gates
    champ_row = leaderboard[0]
    g1 = check_generalization_gap(
        "Domain-Group Generalization Gap (Train vs Test Acc)",
        champ_row["train_accuracy"], champ_row["accuracy"], max_gap=0.05, min_test_score=0.95
    )
    g2 = check_no_nan_inf("Finite Threat Probabilities on 47k Holdout", lambda X_: champ_dom.predict_proba(X_)[:, 1], X_te_dom)
    g3_ok = champ_row["https_slice_phish_recall"] >= 0.94
    g4_ok = champ_row["brier"] <= 0.03
    safety_gates = [
        {"name": g1.name, "passed": g1.passed, "detail": g1.detail},
        {"name": g2.name, "passed": g2.passed, "detail": g2.detail},
        {
            "name": "HTTPS-Spoofed Phishing Recall Gate (>= 94% on IsHTTPS=1 Slice)",
            "passed": g3_ok,
            "detail": f"https_phish_recall={champ_row['https_slice_phish_recall']:.4f}, https_acc={champ_row['https_slice_acc']:.4f}",
        },
        {
            "name": "Probability Calibration Gate (Brier <= 0.03)",
            "passed": g4_ok,
            "detail": f"brier={champ_row['brier']:.5f}",
        },
    ]

    if log_mlflow:
        log_experiment_run(
            experiment_name="sdg9_16_phishing_detection",
            run_name=f"CHAMPION_{champ_name}",
            params={"champion": champ_name, "split": "GroupShuffleSplit_RootDomain", "n_features": len(PROD_URL_DOM_FEATURES)},
            metrics={k: v for k, v in champ_row.items() if isinstance(v, (int, float))},
            tags={"stage": "champion", "sdg": "SDG9_SDG16"},
            model=champ_dom,
            registered_model_name="PhishGuardChampion",
        )

    # Persist artifacts
    joblib.dump(champ_dom, MODEL_DIR / "champion_dom_classifier.joblib")
    joblib.dump(url_fallback, MODEL_DIR / "url_fallback_classifier.joblib")
    joblib.dump(iso_pipe, MODEL_DIR / "zeroday_isolation_forest.joblib")
    (MODEL_DIR / "tld_priors.json").write_text(
        json.dumps({"default_prior": default_prior, "priors": tld_prior_map}, indent=2),
        encoding="utf-8",
    )

    card = {
        "domain": "phishing",
        "title": "PhishGuard Sentinel (SDG 9 & SDG 16)",
        "champion_model": champ_name,
        "label_convention": {"1": "Legitimate", "0": "Phishing"},
        "dataset": {
            "total_rows": len(df),
            "train_rows": len(df_tr),
            "test_rows": len(df_te),
            "unique_root_domains_total": int(groups.nunique()),
            "n_dom_prod_features": len(PROD_URL_DOM_FEATURES),
            "n_url_fallback_features": len(URL_DEALIASED_FEATURES),
        },
        "metrics": champ_row,
        "url_fallback_metrics": url_metrics,
        "leaky_benchmark_metrics": leak_metrics,
        "zeroday_isolation_forest": {
            "phishing_anomaly_flag_rate": round(iso_phish_flag_rate, 4),
            "legit_false_flag_rate": round(iso_legit_fp_rate, 4),
        },
        "calibration_bins": {
            "mean_predicted_phish_prob": [round(float(x), 4) for x in mean_pred],
            "empirical_phish_rate": [round(float(x), 4) for x in frac_pos],
        },
        "feature_weights": feature_weights,
        "leaderboard": leaderboard,
        "safety_gates": safety_gates,
    }
    (MODEL_DIR / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    return card


if __name__ == "__main__":
    summary = run_phishing_pipeline(log_mlflow=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "leaderboard"}, indent=2))
