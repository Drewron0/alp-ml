// Application bootstrap wiring workspace navigation, trace drawer, and initial data loads

import { apiRequest } from "./api.js?v=4";
import { renderExternalCohorts, renderMlopsSummary } from "./mlopsView.js?v=4";
import { applyProfileToForm, initSimulatorView, populateRealSelect, runSimulation } from "./simulatorView.js?v=4";
import { appState } from "./state.js?v=4";

const WORKSPACE_LABELS = {
  simulator: "SDG 3.4 & SDG 1.3 Simulator",
  mlops: "MLflow Registry & Validation Audit",
  cohorts: "CDC BRFSS 2020 Qualitative Behavior Check",
};

function setTrace(endpoint, payload, latencyMs) {
  document.getElementById("trace-meta").textContent =
    `${endpoint} | latency=${latencyMs ?? "-"} ms | ${new Date().toLocaleTimeString()}`;
  document.getElementById("trace-json").textContent = JSON.stringify(payload, null, 2);
}

function showGlobalAlert(message) {
  const banner = document.getElementById("global-alert");
  if (!message) {
    banner.textContent = "";
    banner.classList.add("hidden");
    return;
  }
  banner.textContent = message;
  banner.classList.remove("hidden");
}

function switchWorkspace(target) {
  appState.activeWorkspace = target;
  document.querySelectorAll(".workspace").forEach((el) => el.classList.remove("active"));
  document.querySelectorAll(".dock-pill").forEach((el) => el.classList.remove("active"));

  const ws = document.getElementById(`ws-${target}`);
  const pill = document.querySelector(`.dock-pill[data-target="${target}"]`);
  if (ws) {
    ws.classList.add("active");
  }
  if (pill) {
    pill.classList.add("active");
  }
  document.getElementById("topbar-context").textContent = WORKSPACE_LABELS[target] || WORKSPACE_LABELS.simulator;
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function initTraceDrawer() {
  const drawer = document.getElementById("trace-drawer");
  const openBtn = document.getElementById("toggle-trace-btn");
  const closeBtn = document.getElementById("close-trace-btn");

  const setOpen = (isOpen) => {
    drawer.classList.toggle("open", isOpen);
    drawer.inert = !isOpen;
    openBtn.setAttribute("aria-expanded", String(isOpen));
    drawer.setAttribute("aria-hidden", String(!isOpen));
  };

  openBtn.addEventListener("click", () => setOpen(!drawer.classList.contains("open")));
  closeBtn.addEventListener("click", () => setOpen(false));
  document.addEventListener("keydown", (evt) => {
    if (evt.key === "Escape" && drawer.classList.contains("open")) {
      setOpen(false);
      openBtn.focus();
    }
  });
}

async function bootstrapApp() {
  initTraceDrawer();
  initSimulatorView(setTrace);

  document.querySelectorAll(".dock-pill").forEach((btn) => {
    btn.addEventListener("click", () => switchWorkspace(btn.dataset.target));
  });

  const statusPill = document.getElementById("api-status-pill");
  const statusText = document.getElementById("api-status-text");

  try {
    const { data: health } = await apiRequest("/api/health");
    const gatesOk = health?.safety_gates?.insurance === true;
    statusPill.classList.toggle("degraded", !gatesOk);
    statusText.textContent = gatesOk ? "All 3 Safety Gates Passed" : "Safety Gate Blocked";
    showGlobalAlert("");
  } catch (err) {
    statusPill.classList.add("degraded");
    statusText.textContent = "Service Unavailable";
    showGlobalAlert(err.message || "HealthCost Guard API is currently unavailable.");
    return;
  }

  try {
    const [{ data: mlops }, { data: real }] = await Promise.all([
      apiRequest("/api/mlops/summary"),
      apiRequest("/api/real-samples"),
    ]);
    appState.mlopsData = mlops;
    appState.realCohorts = real.health || [];
    appState.realVerified = real.health_verified || [];
    appState.realSummary = real.verification_summary;

    renderMlopsSummary(mlops);
    populateRealSelect(appState.realCohorts);
    renderExternalCohorts(real, (cohort) => {
      applyProfileToForm(cohort);
      switchWorkspace("simulator");
      runSimulation(setTrace);
    });
  } catch (err) {
    showGlobalAlert(err.message || "Failed loading MLOps audit metadata.");
  }

  await runSimulation(setTrace);
}

window.addEventListener("DOMContentLoaded", bootstrapApp);
