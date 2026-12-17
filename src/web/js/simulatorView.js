// Risk simulator form validation, race-guarded prediction dispatch, and A/B profile contrasts

import { apiRequest } from "./api.js?v=4";
import { renderAttributionBar, renderCounterfactuals, renderProfileContrast } from "./charts.js?v=4";
import { createEl, formatNumber, formatUsd } from "./sanitize.js?v=4";
import { appState, isLatestPrediction, nextPredictionToken } from "./state.js?v=4";

const DEFAULT_PROFILE = {
  age: 39,
  bmi: 32.4,
  children: 1,
  sex: "male",
  smoker: "yes",
  region: "southeast",
};

export function initSimulatorView(onTrace) {
  const form = document.getElementById("ins-form");
  const ageRange = document.getElementById("ins-age-range");
  const ageNum = document.getElementById("ins-age");
  const ageVal = document.getElementById("ins-age-val");
  const bmiRange = document.getElementById("ins-bmi-range");
  const bmiNum = document.getElementById("ins-bmi");
  const bmiVal = document.getElementById("ins-bmi-val");
  const realSelect = document.getElementById("ins-real-select");
  const resetBtn = document.getElementById("ins-reset-btn");
  const cmpAgeBtn = document.getElementById("ins-cmp-age-btn");
  const cmpSmokerBtn = document.getElementById("ins-cmp-smoker-btn");

  const syncAge = (val) => {
    ageRange.value = val;
    ageNum.value = val;
    ageVal.textContent = `${val} yrs`;
  };
  const syncBmi = (val) => {
    bmiRange.value = val;
    bmiNum.value = val;
    bmiVal.textContent = `${val} kg/m2`;
  };

  ageRange.addEventListener("input", () => syncAge(ageRange.value));
  ageNum.addEventListener("input", () => syncAge(ageNum.value));
  bmiRange.addEventListener("input", () => syncBmi(bmiRange.value));
  bmiNum.addEventListener("input", () => syncBmi(bmiNum.value));

  resetBtn.addEventListener("click", () => {
    applyProfileToForm(DEFAULT_PROFILE);
    runSimulation(onTrace);
  });

  cmpAgeBtn.addEventListener("click", () => runContrast("age", onTrace));
  cmpSmokerBtn.addEventListener("click", () => runContrast("smoker", onTrace));

  realSelect.addEventListener("change", () => {
    const idx = realSelect.value;
    if (idx === "") {
      return;
    }
    const cohort = appState.realCohorts[Number(idx)];
    if (cohort) {
      applyProfileToForm(cohort);
      runSimulation(onTrace);
    }
  });

  form.addEventListener("submit", (evt) => {
    evt.preventDefault();
    runSimulation(onTrace);
  });
}

export function applyProfileToForm(profile) {
  document.getElementById("ins-age-range").value = profile.age;
  document.getElementById("ins-age").value = profile.age;
  document.getElementById("ins-age-val").textContent = `${profile.age} yrs`;

  document.getElementById("ins-bmi-range").value = profile.bmi;
  document.getElementById("ins-bmi").value = profile.bmi;
  document.getElementById("ins-bmi-val").textContent = `${profile.bmi} kg/m2`;

  document.getElementById("ins-children").value = profile.children;
  document.getElementById("ins-sex").value = profile.sex;
  document.getElementById("ins-smoker").value = profile.smoker;
  document.getElementById("ins-region").value = profile.region;
}

export function populateRealSelect(cohorts) {
  const sel = document.getElementById("ins-real-select");
  while (sel.options.length > 1) {
    sel.remove(1);
  }
  cohorts.forEach((row, idx) => {
    const label = `${row.profile_name || row.region} (age ${row.age}, BMI ${row.bmi}, smoker=${row.smoker})`;
    const opt = createEl("option", "", label);
    opt.value = String(idx);
    sel.appendChild(opt);
  });
}

function readAndValidateForm() {
  const ageRaw = document.getElementById("ins-age").value.trim();
  const bmiRaw = document.getElementById("ins-bmi").value.trim();
  const childRaw = document.getElementById("ins-children").value.trim();

  const age = Number(ageRaw);
  const bmi = Number(bmiRaw);
  const children = Number(childRaw);

  if (!Number.isInteger(age) || age < 18 || age > 100) {
    return { error: "Age must be a whole integer between 18 and 100 years." };
  }
  if (!Number.isFinite(bmi) || bmi < 12 || bmi > 65) {
    return { error: "Body Mass Index (BMI) must be between 12.0 and 65.0 kg/m2." };
  }
  if (!Number.isInteger(children) || children < 0 || children > 12) {
    return { error: "Dependents (children) must be a whole integer between 0 and 12." };
  }

  return {
    payload: {
      age,
      bmi,
      children,
      sex: document.getElementById("ins-sex").value,
      smoker: document.getElementById("ins-smoker").value,
      region: document.getElementById("ins-region").value,
    },
  };
}

async function runContrast(mode, onTrace) {
  const parsed = readAndValidateForm();
  if (parsed.error) {
    return;
  }
  const base = parsed.payload;
  const isAge = mode === "age";
  const profileA = isAge ? { ...base, age: 27 } : { ...base, smoker: "no" };
  const profileB = isAge ? { ...base, age: 51 } : { ...base, smoker: "yes" };
  const title = isAge
    ? "Cross-Sectional Age Q1 (27) vs Q3 (51)"
    : "Smoking Status Non-Smoker vs Smoker";

  try {
    const { data, elapsedMs } = await apiRequest(
      "/api/compare/insurance",
      {
        method: "POST",
        body: JSON.stringify({ profile_a: profileA, profile_b: profileB }),
      },
      10000
    );
    renderProfileContrast({ ...data, title });
    onTrace("/api/compare/insurance", { request: { profile_a: profileA, profile_b: profileB }, response: data }, data.latency_ms ?? elapsedMs);
  } catch (err) {
    const errBox = document.getElementById("ins-form-error");
    errBox.textContent = err.message || "Profile comparison failed.";
    errBox.classList.remove("hidden");
  }
}

export async function runSimulation(onTrace) {
  const errBox = document.getElementById("ins-form-error");
  const submitBtn = document.getElementById("ins-submit-btn");
  errBox.classList.add("hidden");
  errBox.textContent = "";

  const parsed = readAndValidateForm();
  if (parsed.error) {
    errBox.textContent = parsed.error;
    errBox.classList.remove("hidden");
    return;
  }

  const { seq, signal } = nextPredictionToken();
  submitBtn.disabled = true;
  submitBtn.textContent = "Calculating...";

  try {
    const { data, elapsedMs } = await apiRequest(
      "/api/predict/insurance",
      {
        method: "POST",
        body: JSON.stringify(parsed.payload),
        signal,
      },
      10000
    );
    if (!isLatestPrediction(seq)) {
      return;
    }
    renderPredictionResult(data);
    onTrace("/api/predict/insurance", { request: parsed.payload, response: data }, data.latency_ms ?? elapsedMs);
  } catch (err) {
    if (err && err.name === "AbortError") {
      return;
    }
    if (!isLatestPrediction(seq)) {
      return;
    }
    errBox.textContent = err.message || "Prediction request failed.";
    errBox.classList.remove("hidden");
  } finally {
    if (isLatestPrediction(seq)) {
      submitBtn.disabled = false;
      submitBtn.textContent = "Calculate Health Cost";
    }
  }
}

function renderPredictionResult(data) {
  document.getElementById("ins-model-chip").textContent = `Champion: ${data.model}`;
  document.getElementById("ins-cost-big").textContent = formatUsd(data.predicted_annual_cost);

  const deltaSign = data.baseline_delta >= 0 ? "+" : "";
  document.getElementById("ins-baseline-sub").textContent =
    `${formatUsd(data.monthly_equivalent)}/mo | OLS Baseline diff: ${deltaSign}${formatUsd(data.baseline_delta)}`;

  const riskPill = document.getElementById("ins-risk-pill");
  riskPill.textContent = data.risk_tier;
  riskPill.className = `tier-pill ${String(data.risk_tier).toLowerCase()}`;

  document.getElementById("ins-bmi-cat").textContent = data.bmi_category;
  document.getElementById("ins-baseline-val").textContent = formatUsd(data.baseline_annual_cost);
  document.getElementById("ins-latency").textContent = `${formatNumber(data.latency_ms, 1)} ms`;

  renderAttributionBar(data.feature_weights);
  renderCounterfactuals(data.counterfactuals);
}
