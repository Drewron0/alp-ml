// MLOps provenance, validation gate, fairness audit, and external CDC/WHO benchmark views

import { clearNode, createEl, formatNumber, formatUsd } from "./sanitize.js";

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
  appendKvRow(valBody, "Train / Holdout Split (Seed)", `${card.dataset?.train_rows} / ${card.dataset?.test_rows} (seed=${card.dataset?.random_state})`);

  // Safety gates block
  const gatesBody = document.getElementById("safety-gates-body");
  clearNode(gatesBody);
  const gates = card.safety_gates || [];
  const allPassed = gates.length > 0 && gates.every((g) => g.passed);
  document.getElementById("gate-summary-badge").textContent = allPassed ? "4 / 4 PASSED" : "BLOCKED";
  gates.forEach((gate) => {
    const row = createEl("div", "gate-row");
    const title = createEl("span", "", `${gate.passed ? "[PASS]" : "[FAIL]"} ${gate.name}`);
    const detail = createEl("span", "mono micro-note", gate.detail);
    row.appendChild(title);
    row.appendChild(detail);
    gatesBody.appendChild(row);
  });

  // 8-model tournament leaderboard
  const lbBody = document.getElementById("leaderboard-tbody");
  clearNode(lbBody);
  (card.leaderboard || []).forEach((row, idx) => {
    const tr = createEl("tr");
    const nameLabel = idx === 0 ? `${row.model} (Champion)` : row.model;
    tr.appendChild(createEl("td", idx === 0 ? "mono" : "", nameLabel));
    tr.appendChild(createEl("td", "mono tabular", formatNumber(row.cv_r2, 4)));
    tr.appendChild(createEl("td", "mono tabular", formatUsd(row.cv_mae)));
    tr.appendChild(createEl("td", "mono tabular", formatUsd(row.cv_rmse)));
    tr.appendChild(createEl("td", "mono tabular", formatNumber(row.train_r2, 4)));
    tr.appendChild(createEl("td", "mono tabular", formatNumber(row.test_r2, 4)));
    tr.appendChild(createEl("td", "mono tabular", formatUsd(row.test_mae)));
    tr.appendChild(createEl("td", "mono tabular", formatUsd(row.test_rmse)));
    lbBody.appendChild(tr);
  });

  // Subgroup fairness audit
  const fairBody = document.getElementById("fairness-tbody");
  clearNode(fairBody);
  const slices = [
    ...(card.fairness_audit?.sex || []).map((s) => ({ ...s, sliceCol: "sex" })),
    ...(card.fairness_audit?.region || []).map((s) => ({ ...s, sliceCol: "region" })),
  ];
  slices.forEach((s) => {
    const tr = createEl("tr");
    tr.appendChild(createEl("td", "", `${s.sliceCol}:${s.group}`));
    tr.appendChild(createEl("td", "mono tabular", String(s.count)));
    tr.appendChild(createEl("td", "mono tabular", formatUsd(s.mae)));
    tr.appendChild(createEl("td", "mono tabular", formatUsd(s.rmse)));
    tr.appendChild(createEl("td", "mono tabular", `${s.mean_bias >= 0 ? "+" : ""}${formatUsd(s.mean_bias)}`));
    fairBody.appendChild(tr);
  });

  // Clustering & MLflow Registry summary
  const regBody = document.getElementById("clustering-registry-body");
  clearNode(regBody);
  const mlf = summary.mlflow || {};
  document.getElementById("mlflow-status-badge").textContent = mlf.status === "ok" ? "MLFLOW ACTIVE" : "DEGRADED";
  const k2 = (card.clustering?.kmeans_sweep || []).find((r) => r.k === 2);
  const k2Text = k2 ? ` | k=2 stat peak=${k2.silhouette}` : "";
  appendKvRow(regBody, "K-Means Silhouette / DBI", `${card.clustering?.silhouette} / ${card.clustering?.davies_bouldin} (k=${card.clustering?.k}${k2Text})`);
  appendKvRow(regBody, "DBSCAN Outliers (Train)", `${card.clustering?.dbscan_outliers_train} (eps=${card.clustering?.dbscan_eps}, min=${card.clustering?.dbscan_min_samples})`);
  appendKvRow(regBody, "80% Quantile Calibration", `${formatNumber((card.interval_coverage_80pct || 0) * 100, 1)}% (95% binomial band: 75%-85%)`);
  appendKvRow(regBody, "Tuning Child Runs", `${card.tuning_child_runs_total ?? "--"} nested MLflow child runs`);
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
    const ivText = row.pred_p10 ? `${formatUsd(row.pred_p10)} - ${formatUsd(row.pred_p90)}` : "--";
    tr.appendChild(createEl("td", "mono tabular", ivText));
    tr.appendChild(createEl("td", "mono", row.is_density_outlier ? "OOD" : "In-Dist"));

    const actionTd = createEl("td");
    const btn = createEl("button", "btn-outline touch-target", "Inspect");
    btn.type = "button";
    btn.addEventListener("click", () => onSelectProfile(row));
    actionTd.appendChild(btn);
    tr.appendChild(actionTd);
    tbody.appendChild(tr);
  });
}
