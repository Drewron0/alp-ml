// Safe visual components for feature attribution share, A/B profile comparison, and counterfactuals

import { clearNode, createEl, formatNumber, formatUsd } from "./sanitize.js";

const ATTR_PALETTE = ["#0B5C55", "#1E6F68", "#4B8B84", "#84A9A4", "#B7C9C6", "#D4D7D2"];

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

export function renderProfileContrast(contrast) {
  const container = document.getElementById("ins-compare-result");
  clearNode(container);
  if (!contrast) {
    return;
  }
  const card = createEl("div", "cf-card");
  const left = createEl("div");
  left.appendChild(createEl("div", "cf-title", contrast.title));
  left.appendChild(
    createEl("div", "cf-change mono", `${formatUsd(contrast.cost_a)} vs ${formatUsd(contrast.cost_b)}/yr`)
  );

  const right = createEl("div", "cf-delta tabular");
  const sign = contrast.delta_b_minus_a >= 0 ? "+" : "";
  right.appendChild(createEl("div", "", `${sign}${formatUsd(contrast.delta_b_minus_a)}/yr`));
  right.appendChild(createEl("div", "micro-note", `${sign}${formatNumber(contrast.pct_change, 1)}% associative difference`));

  card.appendChild(left);
  card.appendChild(right);
  container.appendChild(card);
}

export function renderCounterfactuals(scenarios) {
  const container = document.getElementById("ins-counterfactuals");
  clearNode(container);

  if (!Array.isArray(scenarios) || scenarios.length === 0) {
    container.appendChild(createEl("p", "micro-note", "No profile shift scenarios available."));
    return;
  }

  scenarios.forEach((sc) => {
    const card = createEl("div", "cf-card");
    const left = createEl("div");
    left.appendChild(createEl("div", "cf-title", sc.title));
    left.appendChild(createEl("div", "cf-change mono", `${sc.change} -> est. ${formatUsd(sc.projected_cost)}/yr`));

    const right = createEl("div", "cf-delta tabular");
    const isContrast = sc.id === "preventive_protection_buffer";
    const prefix = isContrast ? "Delta: +" : "-";
    right.appendChild(createEl("div", "", `${prefix}${formatUsd(sc.annual_savings)}/yr`));
    right.appendChild(createEl("div", "micro-note", `${formatNumber(sc.reduction_pct, 1)}% difference`));

    card.appendChild(left);
    card.appendChild(right);
    container.appendChild(card);
  });
}
