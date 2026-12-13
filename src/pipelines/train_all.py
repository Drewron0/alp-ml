from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipelines.train_insurance import run_insurance_pipeline
from src.pipelines.train_student import run_student_pipeline
from src.pipelines.train_phishing import run_phishing_pipeline


def main() -> None:
    print("[1/3] Training HealthCost Guard (SDG 3 Insurance)...")
    ins_card = run_insurance_pipeline(log_mlflow=True)
    print(f"  -> Champion: {ins_card['champion_model']} | Test R2={ins_card['metrics']['test_r2']} | MAE=${ins_card['metrics']['test_mae']}")

    print("[2/3] Training EduEquity Advisor (SDG 4 Student Performance)...")
    stu_card = run_student_pipeline(log_mlflow=True)
    print(f"  -> Reg Champion: {stu_card['regression_champion']} (Test R2={stu_card['regression_metrics']['test_r2']}) | Clf Champion: {stu_card['classification_champion']} (AUC={stu_card['classification_metrics']['test_auc']})")

    print("[3/3] Training PhishGuard Sentinel (SDG 9/16 Phishing URL+DOM)...")
    phi_card = run_phishing_pipeline(log_mlflow=True)
    print(f"  -> Champion: {phi_card['champion_model']} | Test F1(Phish)={phi_card['metrics']['phish_f1']} | AUC={phi_card['metrics']['roc_auc']}")

    summary = {
        "insurance_gates_passed": all(g["passed"] for g in ins_card["safety_gates"]),
        "student_gates_passed": all(g["passed"] for g in stu_card["safety_gates"]),
        "phishing_gates_passed": all(g["passed"] for g in phi_card["safety_gates"]),
    }
    print("Safety Gate Summary:", json.dumps(summary, indent=2))
    if not all(summary.values()):
        raise RuntimeError(f"One or more safety gates failed: {summary}")


if __name__ == "__main__":
    main()
