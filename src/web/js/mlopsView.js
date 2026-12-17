// MLOps provenance, validation gate, 3-gate safety audit, 4-model leaderboard, and fairness audit views

import { clearNode, createEl, formatNumber, formatUsd } from "./sanitize.js?v=4";

function appendKvRow(container, key, value) {
  const row = createEl("div", "kv-row");
  row.appendChild(createEl("span", "", key));
  row.appendChild(createEl("span", "mono tabular", value));
  container.appendChild(row);
}

export function renderMlopsSummary(summary) {
  const card = summary?.model_cards?.insurance;
  if (!card) {
    return;
  }

  document.getElementById("ins-badge-r2").textContent = formatNumber(card.metrics?.test_r2, 2);
  document.getElementById("ins-model-chip").textContent = `Champion: ${card.champion_model}`;

  // Validation report block
  const valBody = document.getElementById("val-report-body");
  clearNode(valBody);
  const val = card.validation_report || {};
  document.getElementById("val-sha-badge").textContent = `SHA256 ${(val.data_sha256 || "").slice(0, 12) || "--"}`;
  appendKvRow(valBody, "Gate Status", val.passed ? "PASSED" : "FAILED");
  appendKvRow(valBody, "Raw -> Deduplicated Rows", `${val.raw_rows ?? card.dataset?.raw_rows} -> ${val.valid_rows ?? card.dataset?.deduplicated_rows}`);
  appendKvRow(valBody, "Duplicate Indices Dropped", (val.duplicate_indices || []).join(", ") || "None");
  appendKvRow(valBody, "Dev Split (Train / Val -> Test)", `${card.dataset?.train_rows} / ${card.dataset?.val_rows} -> ${card.dataset?.test_rows} (seed=${card.dataset?.random_state})`);

  // 3-Gate safety audit block
  const gatesBody = document.getElementById("safety-gates-body");
  clearNode(gatesBody);
  const gates = card.safety_gates || [];
  const allPassed = gates.length > 0 && gates.every((g) => g.passed);
  document.getElementById("gate-summary-badge").textContent = allPassed ? `${gates.length} / ${gates.length} PASSED` : "BLOCKED";
  gates.forEach((gate) => {
    const row = createEl("div", "gate-row");
    row.appendChild(createEl("span", "", `${gate.passed ? "[PASS]" : "[FAIL]"} ${gate.name}`));
    row.appendChild(createEl("span", "mono micro-note", gate.detail));
    gatesBody.appendChild(row);
  });

  // 4-model leaderboard
  const lbBody = document.getElementById("leaderboard-tbody");
  clearNode(lbBody);
  (card.leaderboard || []).forEach((row, idx) => {
    const tr = createEl("tr");
    const nameLabel = idx === 0 ? `${row.model} (Champion)` : row.model;
    tr.appendChild(createEl("td", idx === 0 ? "mono" : "", nameLabel));
    tr.appendChild(createEl("td", "mono tabular", formatNumber(row.val_r2, 4)));
    tr.appendChild(createEl("td", "mono tabular", formatUsd(row.val_mae)));
    tr.appendChild(createEl("td", "mono tabular", formatUsd(row.val_rmse)));
    tr.appendChild(createEl("td", "mono tabular", formatNumber(row.train_r2, 4)));
    tr.appendChild(createEl("td", "mono tabular", formatNumber(row.test_r2, 4)));
    tr.appendChild(createEl("td", "mono tabular", formatUsd(row.test_mae)));
    tr.appendChild(createEl("td", "mono tabular", formatUsd(row.test_rmse)));
    lbBody.appendChild(tr);
  });

  // Subgroup fairness audit (sex, region, smoking_bmi)
  const fairBody = document.getElementById("fairness-tbody");
  clearNode(fairBody);
  const slices = [
    ...(card.fairness_audit?.sex || []).map((s) => ({ ...s, sliceCol: "sex" })),
    ...(card.fairness_audit?.region || []).map((s) => ({ ...s, sliceCol: "region" })),
    ...(card.fairness_audit?.smoking_bmi || []).map((s) => ({ ...s, sliceCol: "smoker_bmi" })),
  ];
  slices.forEach((s) => {
    const tr = createEl("tr");
    tr.appendChild(createEl("td", "", `${s.sliceCol}:${s.group}`));
    tr.appendChild(createEl("td", "mono tabular", String(s.count)));
    tr.appendChild(createEl("td", "mono tabular", formatUsd(s.mae)));
    tr.appendChild(createEl("td", "mono tabular", formatUsd(s.max_abs_err)));
    tr.appendChild(createEl("td", "mono tabular", `${s.mean_bias >= 0 ? "+" : ""}${formatUsd(s.mean_bias)}`));
    fairBody.appendChild(tr);
  });

  // MLflow Registry & Penalty summary
  const regBody = document.getElementById("mlflow-registry-body");
  clearNode(regBody);
  const mlf = summary.mlflow || {};
  document.getElementById("mlflow-status-badge").textContent = mlf.status === "ok" ? "MLFLOW ACTIVE" : "DEGRADED";
  const champParams = (card.tuning_best_params || {})[card.champion_model] || {};
  const alphaText = champParams.alpha !== undefined ? `alpha=${champParams.alpha} (zeros=${champParams.n_zero_coefs ?? 0})` : "unpenalized";
  appendKvRow(regBody, "Champion Selection", `${card.champion_model} (${alphaText})`);
  appendKvRow(regBody, "OLS Raw Baseline Val RMSE", `${formatUsd(card.raw_baseline_metrics?.val_rmse)} -> Champ ${formatUsd(card.metrics?.val_rmse)}`);
  appendKvRow(regBody, "Penalty Tuning Child Runs", `${card.tuning_child_runs_total ?? "--"} nested MLflow child runs`);
  appendKvRow(regBody, "Champion MLflow Run ID", (card.champion_run_id || "--").slice(0, 14));
  appendKvRow(regBody, "MLflow Status", mlf.error ? mlf.error : `${(mlf.experiments || []).length} experiment(s) tracked`);
}

export function renderExternalCohorts(payload, onSelectProfile) {
  const strip = document.getElementById("external-summary-strip");
  const tbody = document.getElementById("cohorts-tbody");
  clearNode(strip);
  clearNode(tbody);

  const hs = payload?.verification_summary?.health;
  if (hs) {
    const cells = [
      ["CDC BRFSS 2020 Profiles", `${hs.n_profiles} profiles (AL & AZ; qualitative check)`],
      ["Smoker vs Non-Smoker Mean", `${formatUsd(hs.smoker_mean_pred)} vs ${formatUsd(hs.nonsmoker_mean_pred)}`],
      ["Behavior Monotonicity", `${formatNumber(hs.smoker_multiplier, 2)}x (${hs.monotonic_check_passed ? "SANITY PASS" : "CHECK"})`],
    ];
    cells.forEach(([k, v]) => {
      const box = createEl("div", "spec-cell");
      box.appendChild(createEl("span", "spec-k", k));
      box.appendChild(createEl("span", "spec-v tabular", v));
      strip.appendChild(box);
    });
  }

  const rows = payload?.health_verified?.length ? payload.health_verified : (payload?.health || []);
  rows.forEach((row) => {
    const tr = createEl("tr");
    tr.appendChild(createEl("td", "", row.profile_name || `${row.sex} / ${row.region}`));
    tr.appendChild(createEl("td", "mono tabular", `${row.age} yrs / ${formatNumber(row.bmi, 1)}`));
    tr.appendChild(createEl("td", "mono", row.smoker));
    tr.appendChild(createEl("td", "mono tabular", row.pred_annual_charges ? formatUsd(row.pred_annual_charges) : "--"));

    const actionTd = createEl("td");
    const btn = createEl("button", "btn-outline touch-target", "Inspect");
    btn.type = "button";
    btn.addEventListener("click", () => onSelectProfile(row));
    actionTd.appendChild(btn);
    tr.appendChild(actionTd);
    tbody.appendChild(tr);
  });
}
