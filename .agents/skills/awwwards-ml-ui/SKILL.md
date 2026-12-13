---
name: awwwards-ml-ui
description: >-
  Apply Awwwards-caliber editorial and dark-telemetry UI standards to interactive
  machine learning web applications. Use whenever designing, reviewing, or updating
  HTML/CSS/JS interfaces, dashboards, or model inference portals in this project.
---

# Awwwards ML UI Design Skill

Derived from visual analysis of Awwwards evaluation criteria (40% Design, 30% Usability, 20% Creativity, 10% Content) and inspected Site of the Day winners (*Ethiack*, *Polpharma Biologics*, *premotio*).

## 1. Visual System Rules

1. **2-Color + Neutral Discipline**:
   - **Editorial Light Surface** (for Health & Education workspaces): Warm stone canvas `#F4F4F2`, crisp `#FFFFFF` primary workspace surface, `#14171A` ink, `#5A626A` secondary ink, and a single domain accent (clinical teal `#0B5C55` for HealthCost Guard; deep cobalt `#1E40AF` for EduEquity Advisor).
   - **Dark Cyber-Telemetry Surface** (for Phishing Threat Scanner): Deep teal-obsidian `#0D1B1E`, elevated slate `#13262B`, `#ECFDF5` crisp ink, `#8CA3A8` muted ink, and toxic-mint `#34D399` for verified benign vs sharp coral `#FB7185` for phishing threats. Never use pure `#000000`.
2. **Hairline Architecture over Boxy Drop-Shadows**:
   - Separate sections with `1px solid` or `1px dotted` hairline dividers and surface-value shifts instead of heavy grey `box-shadow` stacks on every card.
3. **Typography & Tabular Precision**:
   - Geometric grotesque display headers with tight tracking (`-0.03em`) paired with crisp sans body copy and `JetBrains Mono` / monospace with `font-variant-numeric: tabular-nums` on every prediction score, currency figure, probability, latency badge, and feature weight.
4. **Proportional Weighted Attribution Bar**:
   - Model feature contributions and risk drivers MUST be displayed using an Awwwards-style proportional horizontal segmented bar where each segment's width equals its normalized driver share, anchored by dotted vertical guides and tabular labels below.
5. **Floating Bottom Pill Dock + Live `Signal Trace` Inspector**:
   - Keep workspace switching in a persistent centered floating bottom pill dock (`HealthCost | EduEquity | PhishGuard | MLOps | Real Bench`).
   - Provide a collapsible monospace `Signal Trace` drawer exposing live request/response JSON, model version, latency (ms), and feature extraction rationale without cluttering the main canvas.
6. **Copywriting & Motion Restraint**:
   - Use concrete, active-voice labels ("Run threat scan", "Simulate intervention", "Load real sample")—never `Lorem ipsum`, never generic `Submit`, and never append `->` to every button.
   - Animate state transitions smoothly (count-ups, bar width transitions) while honoring `prefers-reduced-motion: reduce`.

## 2. Verification Checklist

Before declaring any UI complete:
1. Verify live rendering across desktop (`1280px`) and mobile (`390px`) viewports with zero horizontal overflow.
2. Verify zero browser console errors and zero failed network requests (`>= 400`).
3. Verify keyboard focus visibility, accessible contrast (`>= 4.5:1`), and real interactive round-trips against the FastAPI inference endpoints.
