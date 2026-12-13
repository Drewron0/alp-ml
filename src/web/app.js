(() => {
  const htmlEl = document.documentElement;
  const topbarCtx = document.getElementById("topbar-context");
  const statusText = document.getElementById("api-status-text");
  const traceDrawer = document.getElementById("trace-drawer");
  const traceBtn = document.getElementById("toggle-trace-btn");
  const closeTraceBtn = document.getElementById("close-trace-btn");
  const traceMeta = document.getElementById("trace-meta");
  const traceJson = document.getElementById("trace-json");

  const WORKSPACE_META = {
    insurance: { label: "SDG 3 &middot; HealthCost Guard", theme: "light" },
    student: { label: "SDG 4 &middot; EduEquity Advisor", theme: "light" },
    phishing: { label: "SDG 9 & 16 &middot; PhishGuard Sentinel", theme: "dark" },
    mlops: { label: "MLflow 3.18 &middot; Registry & Safety Gates", theme: "light" },
    realbench: { label: "External Real-Data Verification Bench", theme: "light" },
  };

  let realSamplesCache = { health: [], student: [], phishing: [], verification_summary: null };
  let mlopsCache = null;

  function setTrace(endpoint, payload, latencyMs) {
    traceMeta.textContent = `${endpoint} | latency=${latencyMs ?? "-"} ms | ${new Date().toLocaleTimeString()}`;
    traceJson.textContent = JSON.stringify(payload, null, 2);
  }

  function switchWorkspace(target) {
    document.querySelectorAll(".workspace").forEach((el) => el.classList.remove("active"));
    document.querySelectorAll(".dock-pill").forEach((el) => el.classList.remove("active"));
    const ws = document.getElementById(`ws-${target}`);
    const pill = document.querySelector(`.dock-pill[data-target="${target}"]`);
    if (ws) ws.classList.add("active");
    if (pill) pill.classList.add("active");

    const meta = WORKSPACE_META[target] || WORKSPACE_META.insurance;
    htmlEl.setAttribute("data-workspace", target);
    htmlEl.setAttribute("data-theme", meta.theme);
    topbarCtx.innerHTML = meta.label;
    window.scrollTo({ top: 0, behavior: "smooth" });
    if (target === "mlops") {
      apiJson("/api/mlops/summary").then(renderMlops).catch(() => {});
    }
  }

  document.querySelectorAll(".dock-pill").forEach((btn) => {
    btn.addEventListener("click", () => switchWorkspace(btn.dataset.target));
  });

  traceBtn.addEventListener("click", () => {
    const open = traceDrawer.classList.toggle("open");
    traceBtn.setAttribute("aria-expanded", String(open));
    traceDrawer.setAttribute("aria-hidden", String(!open));
  });

  closeTraceBtn.addEventListener("click", () => {
    traceDrawer.classList.remove("open");
    traceBtn.setAttribute("aria-expanded", "false");
    traceDrawer.setAttribute("aria-hidden", "true");
  });

  function renderProportionalBar(barEl, labelsEl, items, palette) {
    if (!items || !items.length) return;
    const topItems = items.slice(0, 5);
    const total = topItems.reduce((acc, it) => acc + Math.max(0.5, Number(it.weight_pct || 0)), 0);
    barEl.innerHTML = "";
    labelsEl.innerHTML = "";
    topItems.forEach((it, idx) => {
      const pct = (Math.max(0.5, Number(it.weight_pct || 0)) / total) * 100;
      const color = palette[idx % palette.length];
      const seg = document.createElement("div");
      seg.className = "prop-seg";
      seg.style.width = `${pct.toFixed(2)}%`;
      seg.style.background = color;
      seg.title = `${it.feature}: ${it.weight_pct}%`;
      barEl.appendChild(seg);

      const lbl = document.createElement("div");
      lbl.className = "prop-item";
      lbl.innerHTML = `<span>${escapeHtml(it.feature)}</span><strong>${Number(it.weight_pct).toFixed(1)}%</strong>`;
      labelsEl.appendChild(lbl);
    });
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function apiJson(url, options = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || `HTTP ${res.status}`);
    }
    return data;
  }

  // ==================== 1. HEALTHCOST GUARD ====================
  const insForm = document.getElementById("ins-form");
  const insAge = document.getElementById("ins-age");
  const insBmi = document.getElementById("ins-bmi");
  const insAgeVal = document.getElementById("ins-age-val");
  const insBmiVal = document.getElementById("ins-bmi-val");
  const insRealSelect = document.getElementById("ins-real-select");

  insAge.addEventListener("input", () => (insAgeVal.textContent = `${insAge.value} yrs`));
  insBmi.addEventListener("input", () => (insBmiVal.textContent = Number(insBmi.value).toFixed(1)));

  async function runInsurancePredict() {
    const fd = new FormData(insForm);
    const payload = {
      age: Number(fd.get("age")),
      sex: String(fd.get("sex")),
      bmi: Number(fd.get("bmi")),
      children: Number(fd.get("children")),
      smoker: String(fd.get("smoker")),
      region: String(fd.get("region")),
    };
    const res = await apiJson("/api/predict/insurance", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    setTrace("POST /api/predict/insurance", res, res.latency_ms);
    document.getElementById("ins-model-chip").textContent = res.model;
    document.getElementById("ins-cost-big").textContent = `$${res.predicted_annual_cost.toLocaleString("en-US", { maximumFractionDigits: 0 })}`;
    document.getElementById("ins-interval-sub").textContent =
      `80% interval: $${res.interval_80pct.low.toLocaleString("en-US", { maximumFractionDigits: 0 })} - $${res.interval_80pct.high.toLocaleString("en-US", { maximumFractionDigits: 0 })} · $${res.monthly_equivalent.toLocaleString("en-US", { maximumFractionDigits: 0 })} / mo`;

    const pill = document.getElementById("ins-risk-pill");
    pill.textContent = res.risk_tier;
    pill.className = `tier-pill ${res.risk_tier === "CRITICAL" ? "critical" : res.risk_tier === "ELEVATED" ? "elevated" : "safe"}`;

    document.getElementById("ins-bmi-cat").textContent = res.bmi_category;
    document.getElementById("ins-cluster-label").textContent = res.phenotype_cluster.label;
    document.getElementById("ins-latency").textContent = `${res.latency_ms} ms`;

    renderProportionalBar(
      document.getElementById("ins-prop-bar"),
      document.getElementById("ins-prop-labels"),
      res.feature_weights,
      ["#0b5c55", "#148f82", "#34b3a3", "#7ed4c8", "#cbd5e1"]
    );

    const cfList = document.getElementById("ins-cf-list");
    cfList.innerHTML = res.counterfactuals
      .map(
        (c) => `
      <div class="cf-row">
        <div>
          <div class="cf-title">${escapeHtml(c.title)}</div>
          <div class="cf-change mono">${escapeHtml(c.change)} &middot; Projected: $${Number(c.projected_cost).toLocaleString("en-US")}</div>
        </div>
        <div class="cf-delta">-$${Number(c.annual_savings).toLocaleString("en-US")}/yr<br/><span class="muted-note">(${c.reduction_pct}% impact)</span></div>
      </div>`
      )
      .join("");
  }

  insForm.addEventListener("submit", (e) => {
    e.preventDefault();
    runInsurancePredict().catch((err) => setTrace("ERROR /api/predict/insurance", { error: err.message }, 0));
  });

  document.getElementById("ins-reset-btn").addEventListener("click", () => {
    insAge.value = 39;
    insAgeVal.textContent = "39 yrs";
    insBmi.value = 32.4;
    insBmiVal.textContent = "32.4";
    document.getElementById("ins-children").value = 1;
    document.getElementById("ins-sex").value = "male";
    document.getElementById("ins-smoker").value = "yes";
    document.getElementById("ins-region").value = "southeast";
    runInsurancePredict();
  });

  insRealSelect.addEventListener("change", () => {
    const idx = insRealSelect.value;
    if (idx === "") return;
    const row = realSamplesCache.health[Number(idx)];
    if (!row) return;
    insAge.value = row.age;
    insAgeVal.textContent = `${row.age} yrs`;
    insBmi.value = row.bmi;
    insBmiVal.textContent = Number(row.bmi).toFixed(1);
    document.getElementById("ins-children").value = row.children;
    document.getElementById("ins-sex").value = row.sex;
    document.getElementById("ins-smoker").value = row.smoker;
    document.getElementById("ins-region").value = row.region;
    runInsurancePredict();
  });

  // ==================== 2. EDUEQUITY ADVISOR ====================
  const stuForm = document.getElementById("stu-form");
  const stuHours = document.getElementById("stu-hours");
  const stuAtt = document.getElementById("stu-att");
  const stuHoursVal = document.getElementById("stu-hours-val");
  const stuAttVal = document.getElementById("stu-att-val");
  const stuRealSelect = document.getElementById("stu-real-select");

  stuHours.addEventListener("input", () => (stuHoursVal.textContent = `${stuHours.value} hrs`));
  stuAtt.addEventListener("input", () => (stuAttVal.textContent = `${stuAtt.value}%`));

  async function runStudentPredict() {
    const fd = new FormData(stuForm);
    const payload = {
      Hours_Studied: Number(fd.get("Hours_Studied")),
      Attendance: Number(fd.get("Attendance")),
      Parental_Involvement: String(fd.get("Parental_Involvement")),
      Access_to_Resources: String(fd.get("Access_to_Resources")),
      Extracurricular_Activities: String(fd.get("Extracurricular_Activities")),
      Sleep_Hours: Number(fd.get("Sleep_Hours")),
      Previous_Scores: Number(fd.get("Previous_Scores")),
      Motivation_Level: String(fd.get("Motivation_Level")),
      Internet_Access: String(fd.get("Internet_Access")),
      Tutoring_Sessions: Number(fd.get("Tutoring_Sessions")),
      Family_Income: String(fd.get("Family_Income")),
      Teacher_Quality: String(fd.get("Teacher_Quality")),
      School_Type: String(fd.get("School_Type")),
      Peer_Influence: String(fd.get("Peer_Influence")),
      Physical_Activity: Number(fd.get("Physical_Activity")),
      Learning_Disabilities: String(fd.get("Learning_Disabilities")),
      Parental_Education_Level: String(fd.get("Parental_Education_Level")),
      Distance_from_Home: String(fd.get("Distance_from_Home")),
      Gender: String(fd.get("Gender")),
    };
    const res = await apiJson("/api/predict/student", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    setTrace("POST /api/predict/student", res, res.latency_ms);
    document.getElementById("stu-model-chip").textContent = `${res.regression_model} + ${res.classification_model}`;
    document.getElementById("stu-score-big").textContent = res.predicted_exam_score.toFixed(1);
    document.getElementById("stu-risk-sub").textContent =
      `At-risk probability: ${(res.at_risk_probability * 100).toFixed(1)}% (Alert cutoff: ${(res.at_risk_threshold * 100).toFixed(0)}%)`;

    const pill = document.getElementById("stu-tier-pill");
    pill.textContent = res.at_risk_alert ? "AT RISK ALERT" : res.performance_tier.replace(/_/g, " ");
    pill.className = `tier-pill ${res.at_risk_alert ? "critical" : res.performance_tier === "HIGH_ACHIEVER" ? "safe" : "elevated"}`;

    document.getElementById("stu-persona-label").textContent = res.equity_persona.label;
    document.getElementById("stu-indices").textContent = `${res.support_index} / ${res.equity_barrier_index}`;
    document.getElementById("stu-latency").textContent = `${res.latency_ms} ms`;

    renderProportionalBar(
      document.getElementById("stu-prop-bar"),
      document.getElementById("stu-prop-labels"),
      res.feature_weights,
      ["#1e40af", "#2563eb", "#60a5fa", "#93c5fd", "#cbd5e1"]
    );

    const ivList = document.getElementById("stu-iv-list");
    ivList.innerHTML = res.interventions
      .slice(0, 4)
      .map(
        (iv) => `
      <div class="cf-row">
        <div>
          <div class="cf-title">${escapeHtml(iv.title)}</div>
          <div class="cf-change mono">${escapeHtml(iv.change)} &middot; Projected Score: ${iv.projected_score}</div>
        </div>
        <div class="cf-delta">+${iv.score_gain.toFixed(2)} pts<br/><span class="muted-note">(${iv.risk_reduction_pct >= 0 ? "-" : "+"}${Math.abs(iv.risk_reduction_pct)}% risk)</span></div>
      </div>`
      )
      .join("");
  }

  stuForm.addEventListener("submit", (e) => {
    e.preventDefault();
    runStudentPredict().catch((err) => setTrace("ERROR /api/predict/student", { error: err.message }, 0));
  });

  document.getElementById("stu-reset-btn").addEventListener("click", () => {
    stuHours.value = 16;
    stuHoursVal.textContent = "16 hrs";
    stuAtt.value = 76;
    stuAttVal.textContent = "76%";
    document.getElementById("stu-prev").value = 65;
    document.getElementById("stu-tut").value = 1;
    document.getElementById("stu-sleep").value = 6;
    document.getElementById("stu-res").value = "Low";
    document.getElementById("stu-par").value = "Medium";
    document.getElementById("stu-mot").value = "Medium";
    document.getElementById("stu-inc").value = "Low";
    document.getElementById("stu-net").value = "Yes";
    document.getElementById("stu-dist").value = "Moderate";
    document.getElementById("stu-tq").value = "Medium";
    document.getElementById("stu-peer").value = "Neutral";
    document.getElementById("stu-ld").value = "No";
    runStudentPredict();
  });

  stuRealSelect.addEventListener("change", () => {
    const idx = stuRealSelect.value;
    if (idx === "") return;
    const row = realSamplesCache.student[Number(idx)];
    if (!row) return;
    stuHours.value = row.Hours_Studied;
    stuHoursVal.textContent = `${row.Hours_Studied} hrs`;
    stuAtt.value = row.Attendance;
    stuAttVal.textContent = `${row.Attendance}%`;
    document.getElementById("stu-prev").value = row.Previous_Scores;
    document.getElementById("stu-tut").value = row.Tutoring_Sessions;
    document.getElementById("stu-sleep").value = row.Sleep_Hours;
    document.getElementById("stu-res").value = row.Access_to_Resources;
    document.getElementById("stu-par").value = row.Parental_Involvement;
    document.getElementById("stu-mot").value = row.Motivation_Level;
    document.getElementById("stu-inc").value = row.Family_Income;
    document.getElementById("stu-net").value = row.Internet_Access;
    document.getElementById("stu-dist").value = row.Distance_from_Home;
    document.getElementById("stu-tq").value = row.Teacher_Quality;
    document.getElementById("stu-peer").value = row.Peer_Influence;
    document.getElementById("stu-ld").value = row.Learning_Disabilities;
    runStudentPredict();
  });

  // ==================== 3. PHISHGUARD SENTINEL ====================
  const phiForm = document.getElementById("phi-form");
  const phiUrlInput = document.getElementById("phi-url");
  const phiFetchDom = document.getElementById("phi-fetch-dom");
  const phiScanBtn = document.getElementById("phi-scan-btn");

  async function runPhishingScan() {
    phiScanBtn.disabled = true;
    phiScanBtn.textContent = "Scanning...";
    try {
      const res = await apiJson("/api/predict/phishing", {
        method: "POST",
        body: JSON.stringify({
          url: phiUrlInput.value.trim(),
          fetch_live_dom: phiFetchDom.checked,
        }),
      });
      setTrace("POST /api/predict/phishing", res, res.latency_ms);
      document.getElementById("phi-model-chip").textContent = res.model;
      document.getElementById("phi-verdict-big").textContent = res.verdict;
      document.getElementById("phi-prob-sub").textContent =
        `Phishing Risk: ${(res.phishing_probability * 100).toFixed(1)}% · Mode: ${res.inference_mode}`;

      const pill = document.getElementById("phi-status-pill");
      pill.textContent = res.verdict === "PHISHING" ? "MALICIOUS THREAT" : res.verdict === "SUSPICIOUS" ? "ANOMALY REVIEW" : "VERIFIED SAFE";
      pill.className = `tier-pill ${res.verdict === "PHISHING" ? "critical" : res.verdict === "SUSPICIOUS" ? "elevated" : "safe"}`;

      document.getElementById("phi-http-status").textContent = res.http_status ?? "Offline";
      document.getElementById("phi-zeroday").textContent = res.zeroday_anomaly ? `Anomaly (${res.zeroday_score})` : `Normal (${res.zeroday_score})`;
      document.getElementById("phi-title").textContent = res.page_title || (res.error ? `Fallback: ${res.error}` : "No <title>");
      document.getElementById("phi-latency").textContent = `${res.latency_ms} ms`;

      renderProportionalBar(
        document.getElementById("phi-prop-bar"),
        document.getElementById("phi-prop-labels"),
        res.feature_weights,
        ["#34d399", "#10b981", "#2dd4bf", "#38bdf8", "#64748b"]
      );

      document.getElementById("phi-signal-list").innerHTML = res.signals
        .map((s) => `<li>${escapeHtml(s)}</li>`)
        .join("");

      const ef = res.extracted_features || {};
      const showKeys = [
        "host_len_no_www", "n_subdomains", "is_paas_host", "host_entropy",
        "brand_in_subdomain_or_path", "LineOfCode", "NoOfSelfRef", "NoOfExternalRef",
        "HasPasswordField", "HasCopyrightInfo", "HasSocialNet", "rich_site_score"
      ];
      document.getElementById("phi-feature-grid").innerHTML = showKeys
        .map((k) => `<div class="mini-kv"><span>${escapeHtml(k)}</span><strong>${Number(ef[k] ?? 0).toFixed(k === "host_entropy" ? 2 : 0)}</strong></div>`)
        .join("");
    } catch (err) {
      setTrace("ERROR /api/predict/phishing", { error: err.message }, 0);
      document.getElementById("phi-verdict-big").textContent = "BLOCKED";
      document.getElementById("phi-prob-sub").textContent = err.message;
    } finally {
      phiScanBtn.disabled = false;
      phiScanBtn.textContent = "Run Threat Scan";
    }
  }

  phiForm.addEventListener("submit", (e) => {
    e.preventDefault();
    runPhishingScan();
  });

  // ==================== 4. MLOPS REGISTRY & REAL BENCH ====================
  function renderMlops(data) {
    mlopsCache = data;
    const cards = data.model_cards;
    const tel = data.telemetry;
    const insR2 = cards.insurance?.metrics?.test_r2 ?? 0;
    const stuAuc = cards.student?.classification_metrics?.test_auc ?? 0;
    const phiF1 = cards.phishing?.metrics?.phish_f1 ?? 0;
    document.getElementById("ins-badge-r2").textContent = Number(insR2).toFixed(2);
    document.getElementById("stu-badge-auc").textContent = Number(stuAuc).toFixed(2);
    document.getElementById("phi-badge-auc").textContent = Number(phiF1).toFixed(3);

    const allGates = [
      ...(cards.insurance?.safety_gates || []),
      ...(cards.student?.safety_gates || []),
      ...(cards.phishing?.safety_gates || []),
    ];
    const passedCount = allGates.filter((g) => g.passed).length;
    document.getElementById("mlops-gates-count").textContent = `${passedCount}/${allGates.length}`;
    statusText.textContent = `${passedCount}/${allGates.length} Safety Gates OK`;

    document.getElementById("tel-total").textContent = tel.total_requests;
    document.getElementById("tel-alerts").textContent = tel.high_risk_alerts;

    const exps = data.mlflow?.experiments || [];
    const totalRuns = exps.reduce((a, b) => a + (b.run_count || 0), 0);
    document.getElementById("tel-runs").textContent = totalRuns;
    document.getElementById("tel-models").textContent = (data.mlflow?.registered_models || []).length;

    const gateCardsHtml = [
      ["HealthCost Guard (SDG 3)", cards.insurance?.safety_gates || []],
      ["EduEquity Advisor (SDG 4)", cards.student?.safety_gates || []],
      ["PhishGuard Sentinel (SDG 9/16)", cards.phishing?.safety_gates || []],
    ]
      .map(
        ([title, gates]) => `
      <div class="gate-card">
        <h3>${escapeHtml(title)}</h3>
        ${gates
          .map(
            (g) => `
          <div class="gate-item">
            <span class="gate-badge ${g.passed ? "ok" : "fail"}">${g.passed ? "PASS" : "FAIL"}</span>
            <strong>${escapeHtml(g.name)}</strong>
            <div class="muted-note mono">${escapeHtml(g.detail)}</div>
          </div>`
          )
          .join("")}
      </div>`
      )
      .join("");
    document.getElementById("mlops-gates-container").innerHTML = gateCardsHtml;

    const tbody = document.querySelector("#mlops-runs-table tbody");
    const rows = [];
    exps.forEach((exp) => {
      (exp.runs || []).slice(0, 10).forEach((run) => {
        const mEntries = Object.entries(run.metrics || {});
        const m1 = mEntries[0] ? `${mEntries[0][0]}=${mEntries[0][1]}` : "-";
        const m2 = mEntries[1] ? `${mEntries[1][0]}=${mEntries[1][1]}` : "-";
        rows.push(`
          <tr>
            <td class="mono">${escapeHtml(exp.name)}</td>
            <td><strong>${escapeHtml(run.run_name || "-")}</strong></td>
            <td class="mono tabular">${escapeHtml(m1)}</td>
            <td class="mono tabular">${escapeHtml(m2)}</td>
            <td><span class="gate-badge ok">${escapeHtml(run.status)}</span></td>
          </tr>
        `);
      });
    });
    tbody.innerHTML = rows.join("");
  }

  function renderRealBench(summary) {
    if (!summary) return;
    const h = summary.health || {};
    const s = summary.student || {};
    const p = summary.phishing || {};
    const cards = [
      {
        title: "01 · CDC BRFSS + WHO + World Bank",
        items: [
          ["Real Profiles Evaluated", h.n_profiles],
          ["Non-Smoker Mean Pred", `$${h.nonsmoker_mean_pred}`],
          ["Active Smoker Mean Pred", `$${h.smoker_mean_pred}`],
          ["Smoker Cost Multiplier", `${h.smoker_multiplier}x`],
          ["Domain Monotonicity", h.monotonic_check_passed ? "PASS" : "FAIL"],
        ],
      },
      {
        title: "02 · UCI 320 Portuguese Students",
        items: [
          ["Real Student Records", s.n_students],
          ["Corr w/ UCI G3 (Non-Dropout)", s.corr_non_dropout_uci_G3 ?? s.corr_with_real_uci_G3],
          ["Low-Tier Mean Pred", s.low_performing_uci_mean_pred],
          ["High-Tier Mean Pred", s.high_performing_uci_mean_pred],
          ["At-Risk Flagged", s.at_risk_flagged_count],
        ],
      },
      {
        title: "03 · OpenPhish + Live Open Web",
        items: [
          ["Live URLs Audited", p.n_urls],
          ["Real-World Accuracy", `${((p.overall_accuracy || 0) * 100).toFixed(1)}%`],
          ["Phishing Recall", `${((p.phishing_recall || 0) * 100).toFixed(1)}%`],
          ["Legitimate Recall", `${((p.legitimate_recall || 0) * 100).toFixed(1)}%`],
          ["Phishing F1", p.phishing_f1],
        ],
      },
    ];
    document.getElementById("real-bench-results").innerHTML = cards
      .map(
        (c) => `
      <div class="bench-card">
        <h3>${escapeHtml(c.title)}</h3>
        ${c.items
          .map(
            ([k, v]) => `
          <div class="bench-kv">
            <span class="muted-note">${escapeHtml(k)}</span>
            <strong class="mono tabular">${escapeHtml(v ?? "-")}</strong>
          </div>`
          )
          .join("")}
      </div>`
      )
      .join("");
  }

  document.getElementById("refresh-mlops-btn").addEventListener("click", async () => {
    const data = await apiJson("/api/mlops/summary");
    renderMlops(data);
    setTrace("GET /api/mlops/summary", data.telemetry, 1);
  });

  document.getElementById("run-real-bench-btn").addEventListener("click", async () => {
    const btn = document.getElementById("run-real-bench-btn");
    const note = document.getElementById("bench-status-note");
    btn.disabled = true;
    note.textContent = "Running all 3 champion models on saved external datasets...";
    try {
      const summary = await apiJson("/api/verify/real-batch", { method: "POST" });
      renderRealBench(summary);
      note.textContent = "Live batch verification complete & saved to data/real_verification/verification_summary.json";
      setTrace("POST /api/verify/real-batch", summary, 1);
    } finally {
      btn.disabled = false;
    }
  });

  // ==================== BOOTSTRAP ====================
  async function bootstrap() {
    try {
      const [mlops, samples] = await Promise.all([
        apiJson("/api/mlops/summary"),
        apiJson("/api/real-samples"),
      ]);
      renderMlops(mlops);
      realSamplesCache = samples;

      (samples.health || []).forEach((row, i) => {
        const opt = document.createElement("option");
        opt.value = String(i);
        opt.textContent = `${row.location} · age ${row.age} · ${row.smoker === "yes" ? "smoker" : "non-smoker"} (BMI ${row.bmi})`;
        insRealSelect.appendChild(opt);
      });

      (samples.student || []).forEach((row, i) => {
        const opt = document.createElement("option");
        opt.value = String(i);
        opt.textContent = `UCI #${row.uci_record_id} (${row.uci_school}) · G3=${row.uci_G3_20pt}/20 · Att=${row.Attendance}%`;
        stuRealSelect.appendChild(opt);
      });

      const presetStrip = document.getElementById("phi-preset-strip");
      (samples.phishing || []).forEach((row) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `preset-chip ${Number(row.true_label) === 0 ? "phish-chip" : ""}`;
        const shortHost = row.url.replace(/^https?:\/\//, "").slice(0, 32);
        btn.textContent = `${Number(row.true_label) === 0 ? "[PHISH]" : "[LEGIT]"} ${shortHost}`;
        btn.addEventListener("click", () => {
          phiUrlInput.value = row.url;
          runPhishingScan();
        });
        presetStrip.appendChild(btn);
      });

      if (samples.verification_summary) {
        renderRealBench(samples.verification_summary);
      }

      await runInsurancePredict();
      await runStudentPredict();
    } catch (err) {
      statusText.textContent = `API error: ${err.message}`;
    }
  }

  bootstrap();
})();
