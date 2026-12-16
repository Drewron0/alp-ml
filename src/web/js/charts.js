// Safe visual components for quantile interval bar, attribution share, and counterfactuals

import { clearNode, createEl, formatNumber, formatUsd } from "./sanitize.js";

const ATTR_PALETTE = ["#0B5C55", "#1E6F68", "#4B8B84", "#84A9A4", "#B7C9C6", "#D4D7D2"];

export function renderIntervalBar(low, point, high) {
  const band = document.getElementById("ins-interval-band");
  const marker = document.getElementById("ins-interval-marker");
  const p10El = document.getElementById("ins-p10-label");
  const ptEl = document.getElementById("ins-point-label");
  const p90El = document.getElementById("ins-p90-label");

  const spanMax = Math.max(high * 1.1, point * 1.1, 65000);
  const leftPct = Math.max(0, Math.min(100, (low / spanMax) * 100));
  const rightPct = Math.max(leftPct, Math.min(100, (high / spanMax) * 100));
  const ptPct = Math.max(leftPct, Math.min(rightPct, (point / spanMax) * 100));

  band.style.left = `${leftPct.toFixed(1)}%`;
  band.style.width = `${Math.max(2, rightPct - leftPct).toFixed(1)}%`;
  marker.style.left = `calc(${ptPct.toFixed(1)}% - 2px)`;

  p10El.textContent = `P10: ${formatUsd(low)}`;
  ptEl.textContent = `Point: ${formatUsd(point)}`;
  p90El.textContent = `P90: ${formatUsd(high)}`;
}

export function renderAttributionBar(weights) {
  const bar = document.getElementById("ins-attribution-bar");
  const legend = document.getElementById("ins-attribution-legend");
  clearNode(bar);
  clearNode(legend);

  if (!Array.isArray(weights) || weights.length === 0) {
    legend.appendChild(createEl("span", "micro-note", "No feature attribution data loaded."));
    return;
  }

  weights.forEach((item, idx) => {
    const pct = Math.max(0, Number(item.weight_pct) || 0);
    const color = ATTR_PALETTE[idx % ATTR_PALETTE.length];

    if (pct > 0.2) {
      const seg = createEl("div", "attr-seg");
      seg.style.width = `${pct.toFixed(2)}%`;
      seg.style.background = color;
      seg.title = `${item.feature}: ${formatNumber(pct, 1)}%`;
      bar.appendChild(seg);
    }

    const row = createEl("div", "attr-item");
    const swatch = createEl("span", "attr-swatch");
    swatch.style.background = color;
    row.appendChild(swatch);
    row.appendChild(createEl("span", "", `${item.feature} `));
    row.appendChild(createEl("span", "mono tabular", `${formatNumber(pct, 1)}%`));
    legend.appendChild(row);
  });
}

export function renderCounterfactuals(scenarios) {
  const container = document.getElementById("ins-counterfactuals");
  clearNode(container);

  if (!Array.isArray(scenarios) || scenarios.length === 0) {
    container.appendChild(createEl("p", "micro-note", "No counterfactual comparison available."));
    return;
  }

  scenarios.forEach((sc) => {
    const card = createEl("div", "cf-card");
    const left = createEl("div");
    left.appendChild(createEl("div", "cf-title", sc.title));
    left.appendChild(createEl("div", "cf-change mono", `${sc.change} -> est. ${formatUsd(sc.projected_cost)}/yr`));

    const right = createEl("div", "cf-delta tabular");
    const isShield = sc.id === "preventive_protection_buffer";
    const prefix = isShield ? "Protected: +" : "-";
    right.appendChild(createEl("div", "", `${prefix}${formatUsd(sc.annual_savings)}/yr`));
    right.appendChild(createEl("div", "micro-note", `${formatNumber(sc.reduction_pct, 1)}% difference`));

    card.appendChild(left);
    card.appendChild(right);
    container.appendChild(card);
  });
}
