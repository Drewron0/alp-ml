from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    davies_bouldin_score,
    f1_score,
    fbeta_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier, XGBRegressor

from src.common.mlflow_utils import log_experiment_run
from src.common.safety import (
    check_generalization_gap,
    check_monotonic_pair,
    check_no_nan_inf,
    regression_subgroup_audit,
)
from src.features.student_features import (
    STUDENT_RAW_FEATURES,
    StudentFeatureEngineer,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "raw" / "student_performance" / "StudentPerformanceFactors.csv"
MODEL_DIR = REPO_ROOT / "models" / "student"
AT_RISK_THRESHOLD_SCORE = 64.0


def run_student_pipeline(log_mlflow: bool = True) -> dict[str, Any]:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(DATA_PATH)
    out_of_range_count = int((raw_df["Exam_Score"] > 100).sum())

    # Isolation Forest anomaly audit on raw numerical + target profile
    df = raw_df.copy()
    num_audit_cols = ["Hours_Studied", "Attendance", "Sleep_Hours", "Previous_Scores", "Tutoring_Sessions", "Exam_Score"]
    iso = IsolationForest(contamination=0.01, random_state=42)
    iso_flags = iso.fit_predict(df[num_audit_cols])
    n_iso_anomalies = int(np.sum(iso_flags == -1))

    # Clean out-of-bounds target (>100 -> 100) for principled modeling while preserving record
    df["Exam_Score_Clean"] = df["Exam_Score"].clip(0, 100).astype(float)
    df["At_Risk"] = (df["Exam_Score_Clean"] <= AT_RISK_THRESHOLD_SCORE).astype(int)

    X = df[STUDENT_RAW_FEATURES]
    y_reg = df["Exam_Score_Clean"]
    y_clf = df["At_Risk"]

    X_train, X_test, y_reg_tr, y_reg_te, y_clf_tr, y_clf_te = train_test_split(
        X, y_reg, y_clf, test_size=0.20, random_state=42, stratify=y_clf
    )

    # ------------------------------------------------------------------
    # 1. Regression Benchmarking (Predicting Continuous Exam_Score)
    # ------------------------------------------------------------------
    reg_candidates: dict[str, tuple[Pipeline, dict[str, Any]]] = {
        "LinearRegression": (
            Pipeline([("feat", StudentFeatureEngineer()), ("scaler", StandardScaler()), ("reg", LinearRegression())]),
            {"family": "linear"},
        ),
        "Ridge": (
            Pipeline([("feat", StudentFeatureEngineer()), ("scaler", StandardScaler()), ("reg", Ridge(alpha=5.0, random_state=42))]),
            {"family": "ridge", "alpha": 5.0},
        ),
        "SVR_RBF": (
            Pipeline([("feat", StudentFeatureEngineer()), ("scaler", StandardScaler()), ("reg", SVR(kernel="rbf", C=5.0, epsilon=0.3))]),
            {"family": "svm", "kernel": "rbf", "C": 5.0},
        ),
        "RandomForest": (
            Pipeline([("feat", StudentFeatureEngineer()), ("reg", RandomForestRegressor(n_estimators=220, max_depth=12, min_samples_leaf=4, random_state=42, n_jobs=-1))]),
            {"family": "random_forest", "n_estimators": 220, "max_depth": 12},
        ),
        "XGBoost": (
            Pipeline([("feat", StudentFeatureEngineer()), ("reg", XGBRegressor(n_estimators=240, max_depth=4, learning_rate=0.04, subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1))]),
            {"family": "xgboost", "n_estimators": 240, "max_depth": 4},
        ),
        "LightGBM": (
            Pipeline([("feat", StudentFeatureEngineer()), ("reg", LGBMRegressor(n_estimators=220, max_depth=4, num_leaves=15, learning_rate=0.04, subsample=0.85, random_state=42, verbose=-1))]),
            {"family": "lightgbm", "n_estimators": 220, "num_leaves": 15},
        ),
        "CatBoost": (
            Pipeline([("feat", StudentFeatureEngineer()), ("reg", CatBoostRegressor(iterations=350, depth=4, learning_rate=0.04, random_seed=42, verbose=0))]),
            {"family": "catboost", "iterations": 350, "depth": 4},
        ),
        "MLP_NeuralNet": (
            Pipeline([("feat", StudentFeatureEngineer()), ("scaler", StandardScaler()), ("reg", MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1.5, max_iter=500, early_stopping=True, random_state=42))]),
            {"family": "ann", "hidden": "(64,32)"},
        ),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    reg_board = []
    fitted_regs: dict[str, Pipeline] = {}
    for name, (pipe, params) in reg_candidates.items():
        cv_res = cross_validate(
            pipe, X_train, y_reg_tr, cv=kf,
            scoring={"r2": "r2", "mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"},
        )
        pipe.fit(X_train, y_reg_tr)
        fitted_regs[name] = pipe
        yp_tr = pipe.predict(X_train)
        yp_te = pipe.predict(X_test)
        metrics = {
            "cv_r2": round(float(np.mean(cv_res["test_r2"])), 4),
            "cv_mae": round(float(-np.mean(cv_res["test_mae"])), 3),
            "cv_rmse": round(float(-np.mean(cv_res["test_rmse"])), 3),
            "train_r2": round(float(r2_score(y_reg_tr, yp_tr)), 4),
            "test_r2": round(float(r2_score(y_reg_te, yp_te)), 4),
            "test_mae": round(float(mean_absolute_error(y_reg_te, yp_te)), 3),
            "test_rmse": round(float(root_mean_squared_error(y_reg_te, yp_te)), 3),
        }
        reg_board.append({"model": name, **metrics})
        if log_mlflow:
            log_experiment_run(
                experiment_name="sdg4_student_performance",
                run_name=f"REG_{name}",
                params={"task": "regression", **params},
                metrics=metrics,
                tags={"sdg": "SDG4_SDG10"},
            )

    reg_board.sort(key=lambda r: r["cv_rmse"])
    reg_champ_name = reg_board[0]["model"]
    reg_champ = fitted_regs[reg_champ_name]

    # ------------------------------------------------------------------
    # 2. Classification Benchmarking (At-Risk Early Warning: Score <= 64)
    # ------------------------------------------------------------------
    pos_rate = float(y_clf_tr.mean())
    spw = float((1.0 - pos_rate) / max(1e-6, pos_rate))
    clf_candidates: dict[str, tuple[Pipeline, dict[str, Any]]] = {
        "LogisticRegression": (
            Pipeline([("feat", StudentFeatureEngineer()), ("scaler", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))]),
            {"family": "logistic"},
        ),
        "DecisionTree_Pruned": (
            Pipeline([("feat", StudentFeatureEngineer()), ("clf", DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, ccp_alpha=0.001, class_weight="balanced", random_state=42))]),
            {"family": "decision_tree", "ccp_alpha": 0.001},
        ),
        "SVC_RBF": (
            Pipeline([("feat", StudentFeatureEngineer()), ("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", C=2.0, class_weight="balanced", probability=True, random_state=42))]),
            {"family": "svm", "kernel": "rbf"},
        ),
        "RandomForest": (
            Pipeline([("feat", StudentFeatureEngineer()), ("clf", RandomForestClassifier(n_estimators=220, max_depth=10, min_samples_leaf=8, class_weight="balanced", random_state=42, n_jobs=-1))]),
            {"family": "random_forest"},
        ),
        "XGBoost": (
            Pipeline([("feat", StudentFeatureEngineer()), ("clf", XGBClassifier(n_estimators=220, max_depth=4, learning_rate=0.04, scale_pos_weight=spw, random_state=42, n_jobs=-1, eval_metric="logloss"))]),
            {"family": "xgboost"},
        ),
        "LightGBM": (
            Pipeline([("feat", StudentFeatureEngineer()), ("clf", LGBMClassifier(n_estimators=220, max_depth=4, num_leaves=15, learning_rate=0.04, class_weight="balanced", random_state=42, verbose=-1))]),
            {"family": "lightgbm"},
        ),
        "CatBoost": (
            Pipeline([("feat", StudentFeatureEngineer()), ("clf", CatBoostClassifier(iterations=300, depth=4, learning_rate=0.04, auto_class_weights="Balanced", random_seed=42, verbose=0))]),
            {"family": "catboost"},
        ),
        "MLP_NeuralNet": (
            Pipeline([("feat", StudentFeatureEngineer()), ("scaler", StandardScaler()), ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.0, max_iter=500, early_stopping=True, random_state=42))]),
            {"family": "ann"},
        ),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf_board = []
    fitted_clfs: dict[str, Pipeline] = {}
    for name, (pipe, params) in clf_candidates.items():
        cv_res = cross_validate(pipe, X_train, y_clf_tr, cv=skf, scoring={"auc": "roc_auc", "f1": "f1", "rec": "recall"})
        pipe.fit(X_train, y_clf_tr)
        fitted_clfs[name] = pipe
        prob_te = pipe.predict_proba(X_test)[:, 1]
        pred_te = (prob_te >= 0.5).astype(int)
        metrics = {
            "cv_auc": round(float(np.mean(cv_res["test_auc"])), 4),
            "cv_f1": round(float(np.mean(cv_res["test_f1"])), 4),
            "cv_recall": round(float(np.mean(cv_res["test_rec"])), 4),
            "test_auc": round(float(roc_auc_score(y_clf_te, prob_te)), 4),
            "test_acc": round(float(accuracy_score(y_clf_te, pred_te)), 4),
            "test_precision": round(float(precision_score(y_clf_te, pred_te, zero_division=0)), 4),
            "test_recall": round(float(recall_score(y_clf_te, pred_te, zero_division=0)), 4),
            "test_f1": round(float(f1_score(y_clf_te, pred_te, zero_division=0)), 4),
        }
        clf_board.append({"model": name, **metrics})
        if log_mlflow:
            log_experiment_run(
                experiment_name="sdg4_student_performance",
                run_name=f"CLF_{name}",
                params={"task": "at_risk_classification", **params},
                metrics=metrics,
                tags={"sdg": "SDG4_SDG10"},
            )

    clf_board.sort(key=lambda r: r["cv_auc"], reverse=True)
    clf_champ_name = clf_board[0]["model"]
    clf_champ = fitted_clfs[clf_champ_name]

    # Threshold tuning on validation sub-split for SDG-4 Recall / F2 priority
    X_tr_sub, X_val_sub, _, y_val_sub = train_test_split(
        X_train, y_clf_tr, test_size=0.20, random_state=42, stratify=y_clf_tr
    )
    val_probs = clf_champ.predict_proba(X_val_sub)[:, 1]
    best_thresh, best_f2 = 0.5, 0.0
    for th in np.linspace(0.25, 0.70, 19):
        f2 = float(fbeta_score(y_val_sub, (val_probs >= th).astype(int), beta=2.0, zero_division=0))
        if f2 > best_f2:
            best_f2 = f2
            best_thresh = float(round(th, 3))
    test_probs = clf_champ.predict_proba(X_test)[:, 1]
    tuned_recall = float(recall_score(y_clf_te, (test_probs >= best_thresh).astype(int)))
    tuned_f2 = float(fbeta_score(y_clf_te, (test_probs >= best_thresh).astype(int), beta=2.0))

    # ------------------------------------------------------------------
    # 3. Unsupervised SDG-4 Student Equity Personas (PCA + KMeans + DBSCAN)
    # ------------------------------------------------------------------
    persona_cols = ["Hours_Studied", "Attendance", "Previous_Scores", "support_index", "equity_barrier_index", "academic_engagement"]
    fe = StudentFeatureEngineer().fit(X_train)
    eng_tr = fe.transform(X_train)[persona_cols]
    eng_all = fe.transform(X)[persona_cols]

    persona_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=4, random_state=42)),
        ("kmeans", KMeans(n_clusters=4, n_init=20, random_state=42)),
    ])
    persona_pipe.fit(eng_tr)
    p_labels = persona_pipe.predict(eng_all)
    pca_coords = persona_pipe.named_steps["pca"].transform(persona_pipe.named_steps["scaler"].transform(eng_all))
    sil = float(silhouette_score(pca_coords, p_labels))
    dbi = float(davies_bouldin_score(pca_coords, p_labels))
    db_noise = int(np.sum(DBSCAN(eps=1.1, min_samples=15).fit_predict(pca_coords) == -1))

    tmp_p = df.copy()
    tmp_p["cluster"] = p_labels
    tmp_p["support_index"] = eng_all["support_index"].values
    tmp_p["equity_barrier_index"] = eng_all["equity_barrier_index"].values
    persona_names: dict[int, str] = {}
    used_stu_names: set[str] = set()
    for cid, grp in tmp_p.groupby("cluster"):
        mean_score = grp["Exam_Score_Clean"].mean()
        mean_bar = grp["equity_barrier_index"].mean()
        mean_eng = grp["Hours_Studied"].mean()
        mean_sup = grp["support_index"].mean()
        if mean_bar >= tmp_p["equity_barrier_index"].median() and mean_score >= tmp_p["Exam_Score_Clean"].median():
            pname = "Resilient Self-Starter (High Effort, Higher Barriers)"
        elif mean_bar >= tmp_p["equity_barrier_index"].median():
            pname = "Priority Equity Cohort (Resource & Commute Barriers)"
        elif mean_eng >= tmp_p["Hours_Studied"].median() and mean_sup >= tmp_p["support_index"].median():
            pname = "High-Engagement Supported Achiever"
        elif mean_sup >= tmp_p["support_index"].median():
            pname = "Resource-Supported Steady Learner"
        else:
            pname = "Moderate-Engagement Mainstream Learner"
        if pname in used_stu_names:
            pname = f"{pname} #{int(cid)}"
        used_stu_names.add(pname)
        persona_names[int(cid)] = pname

    # Permutation feature attribution (grouped by raw features)
    perm = permutation_importance(reg_champ, X_test, y_reg_te, n_repeats=10, random_state=42, scoring="r2")
    raw_imp = {col: max(0.0, float(v)) for col, v in zip(STUDENT_RAW_FEATURES, perm.importances_mean)}
    imp_sum = max(1e-9, sum(raw_imp.values()))
    feature_weights = [
        {"feature": k, "weight_pct": round(v / imp_sum * 100.0, 2)}
        for k, v in sorted(raw_imp.items(), key=lambda kv: kv[1], reverse=True)[:8]
    ]

    # Safety & Fairness Verification Gates
    reg_row = reg_board[0]
    g1 = check_generalization_gap(
        "Regression Generalization Gap (Train vs Test R2)",
        reg_row["train_r2"], reg_row["test_r2"], max_gap=0.10, min_test_score=0.65
    )
    low_stu = pd.DataFrame([{
        "Hours_Studied": 6, "Attendance": 62, "Parental_Involvement": "Low",
        "Access_to_Resources": "Low", "Extracurricular_Activities": "No",
        "Sleep_Hours": 5, "Previous_Scores": 55, "Motivation_Level": "Low",
        "Internet_Access": "No", "Tutoring_Sessions": 0, "Family_Income": "Low",
        "Teacher_Quality": "Low", "School_Type": "Public", "Peer_Influence": "Negative",
        "Physical_Activity": 1, "Learning_Disabilities": "Yes",
        "Parental_Education_Level": "High School", "Distance_from_Home": "Far",
        "Gender": "Female",
    }])
    high_stu = pd.DataFrame([{
        "Hours_Studied": 30, "Attendance": 97, "Parental_Involvement": "High",
        "Access_to_Resources": "High", "Extracurricular_Activities": "Yes",
        "Sleep_Hours": 8, "Previous_Scores": 90, "Motivation_Level": "High",
        "Internet_Access": "Yes", "Tutoring_Sessions": 3, "Family_Income": "High",
        "Teacher_Quality": "High", "School_Type": "Private", "Peer_Influence": "Positive",
        "Physical_Activity": 4, "Learning_Disabilities": "No",
        "Parental_Education_Level": "Postgraduate", "Distance_from_Home": "Near",
        "Gender": "Female",
    }])
    g2 = check_monotonic_pair(
        "SDG-4 Domain Invariant (Supported High-Engagement > At-Risk Profile)",
        reg_champ.predict, low_stu, high_stu, min_delta=8.0
    )
    g3 = check_no_nan_inf("Finite Predictions on Holdout (with Missing Imputation)", reg_champ.predict, X_test)
    g4_ok = tuned_recall >= 0.70 and clf_board[0]["test_auc"] >= 0.85
    safety_gates = [
        {"name": g1.name, "passed": g1.passed, "detail": g1.detail},
        {"name": g2.name, "passed": g2.passed, "detail": g2.detail},
        {"name": g3.name, "passed": g3.passed, "detail": g3.detail},
        {
            "name": "Early-Warning Sensitivity Gate (Recall >= 70%, AUC >= 0.85)",
            "passed": g4_ok,
            "detail": f"tuned_thresh={best_thresh}, recall={tuned_recall:.4f}, f2={tuned_f2:.4f}, auc={clf_board[0]['test_auc']:.4f}",
        },
    ]

    reg_pred_te = reg_champ.predict(X_test)
    fairness_gender = regression_subgroup_audit(X_test, "Gender", y_reg_te.values, reg_pred_te)
    fairness_income = regression_subgroup_audit(X_test, "Family_Income", y_reg_te.values, reg_pred_te)

    if log_mlflow:
        log_experiment_run(
            experiment_name="sdg4_student_performance",
            run_name=f"CHAMPION_{reg_champ_name}_plus_{clf_champ_name}",
            params={"reg_champion": reg_champ_name, "clf_champion": clf_champ_name, "at_risk_thresh": best_thresh},
            metrics={
                "reg_test_r2": reg_row["test_r2"],
                "reg_test_mae": reg_row["test_mae"],
                "clf_test_auc": clf_board[0]["test_auc"],
                "clf_tuned_recall": round(tuned_recall, 4),
                "clf_tuned_f2": round(tuned_f2, 4),
            },
            tags={"stage": "champion", "sdg": "SDG4"},
            model=reg_champ,
            registered_model_name="EduEquityRegressorChampion",
        )
        log_experiment_run(
            experiment_name="sdg4_student_performance",
            run_name=f"CHAMPION_CLF_{clf_champ_name}",
            params={"clf_champion": clf_champ_name, "at_risk_thresh": best_thresh},
            metrics={"test_auc": clf_board[0]["test_auc"], "tuned_recall": round(tuned_recall, 4)},
            tags={"stage": "champion_clf", "sdg": "SDG4"},
            model=clf_champ,
            registered_model_name="EduEquityAtRiskChampion",
        )

    joblib.dump(reg_champ, MODEL_DIR / "champion_regressor.joblib")
    joblib.dump(clf_champ, MODEL_DIR / "champion_classifier.joblib")
    joblib.dump({"engineer": fe, "clusterer": persona_pipe}, MODEL_DIR / "persona_bundle.joblib")

    card = {
        "domain": "student",
        "title": "EduEquity Advisor (SDG 4 & SDG 10)",
        "regression_champion": reg_champ_name,
        "classification_champion": clf_champ_name,
        "at_risk_score_cutoff": AT_RISK_THRESHOLD_SCORE,
        "tuned_probability_threshold": best_thresh,
        "tuned_recall": round(tuned_recall, 4),
        "tuned_f2": round(tuned_f2, 4),
        "dataset": {
            "total_rows": len(df),
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "anomalous_score_gt_100": out_of_range_count,
            "isolation_forest_anomalies": n_iso_anomalies,
        },
        "regression_metrics": reg_row,
        "classification_metrics": clf_board[0],
        "regression_leaderboard": reg_board,
        "classification_leaderboard": clf_board,
        "clustering": {
            "k": 4,
            "silhouette": round(sil, 4),
            "davies_bouldin": round(dbi, 4),
            "dbscan_outliers": db_noise,
            "persona_names": persona_names,
            "persona_cols": persona_cols,
        },
        "feature_weights": feature_weights,
        "safety_gates": safety_gates,
        "fairness_audit": {"gender": fairness_gender, "family_income": fairness_income},
    }
    (MODEL_DIR / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    return card


if __name__ == "__main__":
    summary = run_student_pipeline(log_mlflow=True)
    print(json.dumps({k: v for k, v in summary.items() if "leaderboard" not in k}, indent=2))
