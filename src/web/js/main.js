const MAX_COMPARE_PROFILES = 8;
const SAVED_STORAGE_KEY = "healthcost.savedProfiles.v1";

const SEX_OPTIONS = [
  { value: "female", label: "Perempuan" },
  { value: "male", label: "Laki-laki" },
];

const SMOKER_OPTIONS = [
  { value: "no", label: "Tidak" },
  { value: "yes", label: "Merokok" },
];

const REGION_OPTIONS = [
  { value: "southeast", label: "Southeast" },
  { value: "southwest", label: "Southwest" },
  { value: "northeast", label: "Northeast" },
  { value: "northwest", label: "Northwest" },
];

const SEX_LABEL = Object.fromEntries(SEX_OPTIONS.map((o) => [o.value, o.label]));
const SMOKER_FULL = { no: "Tidak merokok", yes: "Merokok" };
const REGION_LABEL = Object.fromEntries(REGION_OPTIONS.map((o) => [o.value, o.label]));

const DEFAULT_BASELINE = {
  age: 27,
  bmi: 29,
  children: 1,
  sex: "female",
  smoker: "no",
  region: "southeast",
};

const usd = new Intl.NumberFormat("id-ID", {
  style: "currency",
  currency: "USD",
  minimumFractionDigits: 0,
  maximumFractionDigits: 0,
});

const usdExact = new Intl.NumberFormat("id-ID", {
  style: "currency",
  currency: "USD",
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

const pctFmt = new Intl.NumberFormat("id-ID", {
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});

// Elements
const toggleSavedBtn = document.querySelector("#toggle-saved");
const savedToggleLabel = document.querySelector("#saved-toggle-label");
const savedDrawer = document.querySelector("#saved-drawer");
const closeSavedBtn = document.querySelector("#close-saved");
const savedCountEl = document.querySelector("#saved-count");
const savedListEl = document.querySelector("#saved-list");
const savedEditorEl = document.querySelector("#saved-editor");

const modelCaptionEl = document.querySelector("#model-caption");
const form = document.querySelector("#profiles");
const tabsContainer = document.querySelector("#profile-tabs");
const addProfileBtn = document.querySelector("#add-profile");
const activeNameInput = document.querySelector("#active-name");
const activeRoleCaption = document.querySelector("#active-role-caption");
const saveActiveBtn = document.querySelector("#save-active");
const dupActiveBtn = document.querySelector("#dup-active");
const delActiveBtn = document.querySelector("#del-active");
const activeFieldsContainer = document.querySelector("#active-fields");
const submitBtn = document.querySelector("#submit-btn");
const formStatus = document.querySelector("#form-status");

const kpiStripEl = document.querySelector("#kpi-strip");
const barChartEl = document.querySelector("#bar-chart");
const deltaChartEl = document.querySelector("#delta-chart");
const scatterChartEl = document.querySelector("#scatter-chart");
const tableBodyEl = document.querySelector("#table-body");
const tableMetaEl = document.querySelector("#table-meta");

let uidCounter = 0;
let revision = 0;
let activeController = null;
let liveTimer = null;
let openSelectCloser = null;
let editingSavedId = null;
let latestRows = [];

function nextId(prefix = "cmp") {
  uidCounter += 1;
  return `${prefix}-${uidCounter}`;
}

function nextSavedId() {
  return `saved-${Date.now()}-${Math.floor(Math.random() * 10000)}`;
}

function nextProfileName(count) {
  const letters = "BCDEFGHIJKLMNOPQRSTUVWXYZ";
  return letters[count] ? `Profil ${letters[count]}` : `Profil ${count + 2}`;
}

function sanitizeData(raw) {
  const age = Math.min(64, Math.max(18, Math.round(Number(raw?.age) || DEFAULT_BASELINE.age)));
  const bmi = Math.min(53, Math.max(16, Number(raw?.bmi) || DEFAULT_BASELINE.bmi));
  const children = Math.min(5, Math.max(0, Math.round(Number(raw?.children) || 0)));
  const sex = SEX_LABEL[raw?.sex] ? raw.sex : DEFAULT_BASELINE.sex;
  const smoker = SMOKER_FULL[raw?.smoker] ? raw.smoker : DEFAULT_BASELINE.smoker;
  const region = REGION_LABEL[raw?.region] ? raw.region : DEFAULT_BASELINE.region;
  return { age, bmi, children, sex, smoker, region };
}

function loadSavedProfiles() {
  try {
    const raw = localStorage.getItem(SAVED_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter((item) => item && typeof item.id === "string" && typeof item.name === "string" && item.data)
      .map((item) => ({
        id: item.id,
        name: item.name.trim().slice(0, 40) || "Profil tersimpan",
        data: sanitizeData(item.data),
      }));
  } catch {
    return [];
  }
}

function persistSavedProfiles() {
  try {
    localStorage.setItem(SAVED_STORAGE_KEY, JSON.stringify(state.saved));
  } catch {
    // Ignore restricted storage errors
  }
}

const baseId = "base";
const state = {
  profiles: [
    { id: baseId, name: "Profil awal", isBaseline: true, data: { ...DEFAULT_BASELINE } },
    { id: nextId(), name: "Profil B", isBaseline: false, data: { ...DEFAULT_BASELINE, age: 51 } },
    { id: nextId(), name: "Profil C", isBaseline: false, data: { ...DEFAULT_BASELINE, smoker: "yes", bmi: 34 } },
  ],
  activeId: baseId,
  saved: loadSavedProfiles(),
};

function getBaseline() {
  return state.profiles[0];
}

function getActiveProfile() {
  return state.profiles.find((p) => p.id === state.activeId) || state.profiles[0];
}

function makeSvgEl(tag, attrs = {}) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

function makeIcon(paths, size = 15, strokeWidth = 2) {
  const svg = makeSvgEl("svg", {
    width: size,
    height: size,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    "stroke-width": strokeWidth,
    "stroke-linecap": "round",
    "stroke-linejoin": "round",
    "aria-hidden": "true",
  });
  for (const d of paths) {
    svg.appendChild(makeSvgEl("path", { d }));
  }
  return svg;
}

function closeOpenSelect() {
  if (openSelectCloser) {
    openSelectCloser();
    openSelectCloser = null;
  }
}

document.addEventListener("click", (event) => {
  if (!event.target.closest(".cselect")) {
    closeOpenSelect();
  }
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    closeOpenSelect();
  }
});

function createCustomSelect({ id, labelId, options, value, onChange }) {
  const wrapper = document.createElement("div");
  wrapper.className = "cselect";

  const trigger = document.createElement("button");
  trigger.type = "button";
  trigger.id = id;
  trigger.className = "cselect-trigger";
  trigger.setAttribute("aria-haspopup", "listbox");
  trigger.setAttribute("aria-expanded", "false");
  trigger.setAttribute("aria-labelledby", `${labelId} ${id}`);

  const valueSpan = document.createElement("span");
  valueSpan.className = "cselect-value";
  const selectedOpt = options.find((o) => o.value === value) || options[0];
  valueSpan.textContent = selectedOpt.label;

  const chev = makeIcon(["M6 9l6 6 6-6"], 16, 2);
  chev.classList.add("cselect-chevron");
  trigger.append(valueSpan, chev);

  const menu = document.createElement("ul");
  menu.className = "cselect-menu";
  menu.setAttribute("role", "listbox");
  menu.setAttribute("aria-labelledby", labelId);
  menu.hidden = true;

  let currentValue = selectedOpt.value;
  let activeIndex = Math.max(0, options.findIndex((o) => o.value === currentValue));

  const optionEls = options.map((opt, idx) => {
    const li = document.createElement("li");
    li.className = "cselect-option";
    li.setAttribute("role", "option");
    li.setAttribute("data-value", opt.value);
    li.setAttribute("aria-selected", String(opt.value === currentValue));

    const text = document.createElement("span");
    text.textContent = opt.label;
    const chk = makeIcon(["M5 12.5l4.5 4.5L19 7.5"], 15, 2.2);
    chk.classList.add("cselect-check");
    li.append(text, chk);

    li.addEventListener("pointerenter", () => {
      activeIndex = idx;
      syncActive();
    });
    li.addEventListener("click", () => {
      commit(opt.value);
      close();
      trigger.focus();
    });
    menu.appendChild(li);
    return li;
  });

  function syncActive() {
    optionEls.forEach((el, idx) => el.classList.toggle("is-active", idx === activeIndex));
  }

  function commit(newVal) {
    currentValue = newVal;
    const matched = options.find((o) => o.value === newVal);
    if (matched) valueSpan.textContent = matched.label;
    optionEls.forEach((el) => el.setAttribute("aria-selected", String(el.getAttribute("data-value") === newVal)));
    onChange(newVal);
  }

  function open() {
    closeOpenSelect();
    const rect = trigger.getBoundingClientRect();
    const spaceBelow = window.innerHeight - rect.bottom;
    wrapper.classList.toggle("is-up", spaceBelow < options.length * 40 + 20 && rect.top > spaceBelow);
    wrapper.classList.add("is-open");
    menu.hidden = false;
    trigger.setAttribute("aria-expanded", "true");
    activeIndex = Math.max(0, options.findIndex((o) => o.value === currentValue));
    syncActive();
    openSelectCloser = close;
  }

  function close() {
    wrapper.classList.remove("is-open", "is-up");
    menu.hidden = true;
    trigger.setAttribute("aria-expanded", "false");
    if (openSelectCloser === close) openSelectCloser = null;
  }

  trigger.addEventListener("click", () => (menu.hidden ? open() : close()));
  trigger.addEventListener("keydown", (event) => {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      if (menu.hidden) open();
      else {
        activeIndex = (activeIndex + (event.key === "ArrowDown" ? 1 : -1) + options.length) % options.length;
        syncActive();
      }
    } else if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      if (menu.hidden) open();
      else {
        commit(options[activeIndex].value);
        close();
      }
    } else if (event.key === "Escape" && !menu.hidden) {
      event.preventDefault();
      close();
    } else if (event.key === "Tab" && !menu.hidden) {
      close();
    }
  });

  wrapper.append(trigger, menu);
  return wrapper;
}

function showStatus(text, isError = false) {
  formStatus.textContent = text;
  formStatus.classList.toggle("is-error", isError);
  formStatus.classList.toggle("is-ok", !isError && Boolean(text));
  if (text && !isError) {
    window.setTimeout(() => {
      if (formStatus.textContent === text) {
        formStatus.textContent = "";
        formStatus.classList.remove("is-ok");
      }
    }, 2400);
  }
}

function summarizeShort(data) {
  return `${data.age} thn, BMI ${data.bmi}, ${data.children} anak, ${SEX_LABEL[data.sex]}, ${SMOKER_FULL[data.smoker]}, ${REGION_LABEL[data.region]}`;
}

function formatSignedUsd(value, compact = true) {
  const fmt = compact ? usd : usdExact;
  if (Math.abs(value) < 0.005) return fmt.format(0);
  return value > 0 ? `+${fmt.format(value)}` : `-${fmt.format(Math.abs(value))}`;
}

function formatSignedPct(delta, base) {
  if (!base || Math.abs(delta) < 0.005) return "0,0%";
  const pct = (delta / base) * 100;
  return pct > 0 ? `+${pctFmt.format(pct)}%` : `-${pctFmt.format(Math.abs(pct))}%`;
}

// Saved drawer logic
function updateSavedCounts() {
  savedToggleLabel.textContent = `Tersimpan (${state.saved.length})`;
  savedCountEl.textContent = `${state.saved.length}`;
}

toggleSavedBtn.addEventListener("click", () => {
  const willOpen = savedDrawer.hidden;
  savedDrawer.hidden = !willOpen;
  toggleSavedBtn.setAttribute("aria-expanded", String(willOpen));
});

closeSavedBtn.addEventListener("click", () => {
  savedDrawer.hidden = true;
  toggleSavedBtn.setAttribute("aria-expanded", "false");
});

function renderSavedProfiles() {
  closeOpenSelect();
  updateSavedCounts();
  savedListEl.replaceChildren();

  if (state.saved.length === 0) {
    const empty = document.createElement("p");
    empty.className = "caption saved-empty";
    empty.textContent = "Belum ada profil tersimpan. Klik ikon simpan pada kartu profil.";
    savedListEl.appendChild(empty);
    savedEditorEl.hidden = true;
    editingSavedId = null;
    return;
  }

  for (const saved of state.saved) {
    const row = document.createElement("div");
    row.className = "saved-row";

    const info = document.createElement("div");
    info.className = "saved-info";
    const nameEl = document.createElement("span");
    nameEl.className = "saved-name";
    nameEl.textContent = saved.name;
    const sumEl = document.createElement("span");
    sumEl.className = "caption";
    sumEl.textContent = summarizeShort(saved.data);
    info.append(nameEl, sumEl);

    const actions = document.createElement("div");
    actions.className = "saved-actions";

    const useBaseBtn = document.createElement("button");
    useBaseBtn.type = "button";
    useBaseBtn.className = "btn btn-ghost";
    useBaseBtn.textContent = "Jadikan acuan";
    useBaseBtn.addEventListener("click", () => {
      const base = getBaseline();
      base.name = saved.name;
      base.data = { ...saved.data };
      state.activeId = base.id;
      renderTabs();
      renderActiveEditor();
      scheduleLiveRun();
    });

    const addCmpBtn = document.createElement("button");
    addCmpBtn.type = "button";
    addCmpBtn.className = "btn btn-ghost";
    addCmpBtn.textContent = "Pakai banding";
    addCmpBtn.disabled = state.profiles.length - 1 >= MAX_COMPARE_PROFILES;
    addCmpBtn.addEventListener("click", () => {
      if (state.profiles.length - 1 >= MAX_COMPARE_PROFILES) return;
      const newProf = { id: nextId(), name: saved.name, isBaseline: false, data: { ...saved.data } };
      state.profiles.push(newProf);
      state.activeId = newProf.id;
      renderTabs();
      renderActiveEditor();
      scheduleLiveRun();
    });

    const editBtn = document.createElement("button");
    editBtn.type = "button";
    editBtn.className = "btn btn-ghost";
    editBtn.textContent = "Edit";
    editBtn.addEventListener("click", () => {
      editingSavedId = saved.id;
      renderSavedEditor();
    });

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "btn btn-ghost btn-danger";
    delBtn.textContent = "Hapus";
    delBtn.addEventListener("click", () => {
      state.saved = state.saved.filter((item) => item.id !== saved.id);
      if (editingSavedId === saved.id) editingSavedId = null;
      persistSavedProfiles();
      renderSavedProfiles();
      renderSavedEditor();
    });

    actions.append(useBaseBtn, addCmpBtn, editBtn, delBtn);
    row.append(info, actions);
    savedListEl.appendChild(row);
  }
}

function renderSavedEditor() {
  if (!editingSavedId) {
    savedEditorEl.hidden = true;
    savedEditorEl.replaceChildren();
    return;
  }
  const target = state.saved.find((item) => item.id === editingSavedId);
  if (!target) {
    editingSavedId = null;
    savedEditorEl.hidden = true;
    savedEditorEl.replaceChildren();
    return;
  }

  savedEditorEl.hidden = false;
  savedEditorEl.replaceChildren();

  const draft = { name: target.name, data: { ...target.data } };

  const head = document.createElement("div");
  head.className = "saved-editor-head";
  const nameIn = document.createElement("input");
  nameIn.type = "text";
  nameIn.className = "profile-name-input";
  nameIn.maxLength = 40;
  nameIn.value = draft.name;
  nameIn.setAttribute("aria-label", "Edit nama profil tersimpan");
  nameIn.addEventListener("input", () => {
    draft.name = nameIn.value;
  });
  const cap = document.createElement("span");
  cap.className = "caption";
  cap.textContent = "Edit profil";
  head.append(nameIn, cap);

  const grid = document.createElement("div");
  grid.className = "saved-editor-grid";

  const addNumField = (key, label, min, max, step) => {
    const f = document.createElement("div");
    f.className = "field";
    const lbl = document.createElement("label");
    lbl.className = "field-label";
    lbl.textContent = label;
    const inp = document.createElement("input");
    inp.type = "number";
    inp.className = "field-input";
    inp.min = String(min);
    inp.max = String(max);
    inp.step = String(step);
    inp.value = String(draft.data[key]);
    inp.addEventListener("input", () => {
      draft.data[key] = inp.value === "" ? NaN : Number(inp.value);
    });
    f.append(lbl, inp);
    grid.appendChild(f);
  };

  addNumField("age", "Usia (tahun)", 18, 64, 1);
  addNumField("bmi", "BMI (kg/m²)", 16, 53, "any");
  addNumField("children", "Anak", 0, 5, 1);

  const addSelectField = (key, label, options) => {
    const f = document.createElement("div");
    f.className = "field";
    const lblId = `savededit-${key}-lbl`;
    const lbl = document.createElement("label");
    lbl.className = "field-label";
    lbl.id = lblId;
    lbl.textContent = label;
    const sel = createCustomSelect({
      id: `savededit-${key}`,
      labelId: lblId,
      options,
      value: draft.data[key],
      onChange: (val) => {
        draft.data[key] = val;
      },
    });
    f.append(lbl, sel);
    grid.appendChild(f);
  };

  addSelectField("sex", "Jenis kelamin", SEX_OPTIONS);
  addSelectField("smoker", "Status merokok", [
    { value: "no", label: "Tidak merokok" },
    { value: "yes", label: "Merokok" },
  ]);
  addSelectField("region", "Wilayah AS", REGION_OPTIONS);

  const actions = document.createElement("div");
  actions.className = "saved-editor-actions";
  const note = document.createElement("span");
  note.className = "caption";

  const saveBtn = document.createElement("button");
  saveBtn.type = "button";
  saveBtn.className = "btn btn-primary";
  saveBtn.textContent = "Simpan perubahan";
  saveBtn.addEventListener("click", () => {
    const ok =
      Number.isInteger(Number(draft.data.age)) && draft.data.age >= 18 && draft.data.age <= 64 &&
      Number.isFinite(Number(draft.data.bmi)) && draft.data.bmi >= 16 && draft.data.bmi <= 53 &&
      Number.isInteger(Number(draft.data.children)) && draft.data.children >= 0 && draft.data.children <= 5;
    if (!ok) {
      note.textContent = "Usia 18-64, BMI 16-53, Anak 0-5.";
      note.classList.add("is-error");
      return;
    }
    target.name = draft.name.trim().slice(0, 40) || "Profil tersimpan";
    target.data = sanitizeData(draft.data);
    editingSavedId = null;
    persistSavedProfiles();
    renderSavedProfiles();
    renderSavedEditor();
  });

  const cancelBtn = document.createElement("button");
  cancelBtn.type = "button";
  cancelBtn.className = "btn btn-secondary";
  cancelBtn.textContent = "Batal";
  cancelBtn.addEventListener("click", () => {
    editingSavedId = null;
    renderSavedEditor();
  });

  actions.append(saveBtn, cancelBtn, note);
  savedEditorEl.append(head, grid, actions);
}

// Tabs & left profile editor
function renderTabs() {
  tabsContainer.replaceChildren();
  addProfileBtn.disabled = state.profiles.length - 1 >= MAX_COMPARE_PROFILES;

  for (const prof of state.profiles) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.role = "tab";
    btn.className = "tab-btn";
    btn.setAttribute("aria-selected", String(prof.id === state.activeId));
    btn.setAttribute("data-tab-id", prof.id);

    const dot = document.createElement("span");
    dot.className = "tab-dot";
    if (prof.isBaseline) dot.classList.add("is-base");
    else if (prof.data.smoker === "yes") dot.classList.add("is-smoke");

    const label = document.createElement("span");
    label.textContent = (prof.name || "Profil").trim().slice(0, 14);
    btn.append(dot, label);

    btn.addEventListener("click", () => {
      state.activeId = prof.id;
      renderTabs();
      renderActiveEditor();
      highlightActiveRow();
    });
    tabsContainer.appendChild(btn);
  }
}

function makeSliderField({ key, label, min, max, step, value, extraBottom, onChange }) {
  const wrap = document.createElement("div");
  wrap.className = "field";

  const top = document.createElement("div");
  top.className = "field-top";

  const lbl = document.createElement("label");
  lbl.className = "field-label";
  lbl.setAttribute("for", `active-${key}`);
  lbl.textContent = label;

  const num = document.createElement("input");
  num.type = "number";
  num.id = `active-${key}`;
  num.className = "field-num-inline";
  num.min = String(min);
  num.max = String(max);
  num.step = String(step);
  num.value = String(value);

  top.append(lbl, num);

  const slider = document.createElement("input");
  slider.type = "range";
  slider.className = "slider";
  slider.min = String(min);
  slider.max = String(max);
  slider.step = String(step === "any" ? 0.5 : step);
  slider.value = String(value);
  slider.setAttribute("aria-label", label);

  const err = document.createElement("span");
  err.className = "field-error";

  slider.addEventListener("input", () => {
    const v = Number(slider.value);
    num.value = String(v);
    num.classList.remove("is-invalid");
    err.textContent = "";
    onChange(v);
  });

  num.addEventListener("input", () => {
    const v = Number(num.value);
    const valid =
      num.value !== "" &&
      Number.isFinite(v) &&
      v >= min &&
      v <= max &&
      (step !== 1 || Number.isInteger(v));
    num.classList.toggle("is-invalid", !valid);
    err.textContent = valid ? "" : `${min}-${max}`;
    if (valid) {
      slider.value = String(v);
      onChange(v);
    }
  });

  wrap.append(top, slider);
  if (extraBottom) wrap.appendChild(extraBottom);
  wrap.appendChild(err);
  return wrap;
}

function makeSegmentedField({ label, options, value, riskValue, onChange }) {
  const wrap = document.createElement("div");
  wrap.className = "field";

  const lbl = document.createElement("span");
  lbl.className = "field-label";
  lbl.textContent = label;

  const group = document.createElement("div");
  group.className = "seg-group";

  const buttons = options.map((opt) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "seg-btn";
    if (riskValue && opt.value === riskValue) b.classList.add("seg-risk");
    b.setAttribute("aria-pressed", String(opt.value === value));
    b.textContent = opt.label;
    b.addEventListener("click", () => {
      buttons.forEach((other) => other.setAttribute("aria-pressed", String(other === b)));
      onChange(opt.value);
    });
    group.appendChild(b);
    return b;
  });

  wrap.append(lbl, group);
  return wrap;
}

function buildBmiZoneGuide() {
  const box = document.createElement("div");
  const bar = document.createElement("div");
  bar.className = "bmi-zones";
  for (const cls of ["under", "normal", "over", "obese"]) {
    const seg = document.createElement("span");
    seg.className = `bmi-seg ${cls}`;
    bar.appendChild(seg);
  }
  const labels = document.createElement("div");
  labels.className = "bmi-scale-labels";
  const ticks = [
    { text: "16", pct: 0, align: "left" },
    { text: "25", pct: ((25 - 16) / 37) * 100, align: "center" },
    { text: "30", pct: ((30 - 16) / 37) * 100, align: "center" },
    { text: "40", pct: ((40 - 16) / 37) * 100, align: "center" },
    { text: "53", pct: 100, align: "right" },
  ];
  for (const t of ticks) {
    const s = document.createElement("span");
    s.textContent = t.text;
    s.style.left = `${t.pct.toFixed(1)}%`;
    if (t.align === "center") s.style.transform = "translateX(-50%)";
    else if (t.align === "right") s.style.transform = "translateX(-100%)";
    labels.appendChild(s);
  }
  box.append(bar, labels);
  return box;
}

function renderActiveEditor() {
  closeOpenSelect();
  const prof = getActiveProfile();
  activeNameInput.value = prof.name;
  activeRoleCaption.textContent = prof.isBaseline ? "Acuan" : "Pembanding";
  dupActiveBtn.disabled = state.profiles.length - 1 >= MAX_COMPARE_PROFILES;
  delActiveBtn.hidden = prof.isBaseline || state.profiles.length <= 2;

  activeFieldsContainer.replaceChildren();

  activeFieldsContainer.appendChild(
    makeSliderField({
      key: "age",
      label: "Usia (tahun)",
      min: 18,
      max: 64,
      step: 1,
      value: prof.data.age,
      onChange: (v) => {
        prof.data.age = v;
        scheduleLiveRun();
      },
    })
  );

  activeFieldsContainer.appendChild(
    makeSliderField({
      key: "bmi",
      label: "BMI (kg/m²)",
      min: 16,
      max: 53,
      step: "any",
      value: prof.data.bmi,
      extraBottom: buildBmiZoneGuide(),
      onChange: (v) => {
        prof.data.bmi = v;
        scheduleLiveRun();
      },
    })
  );

  activeFieldsContainer.appendChild(
    makeSliderField({
      key: "children",
      label: "Jumlah anak",
      min: 0,
      max: 5,
      step: 1,
      value: prof.data.children,
      onChange: (v) => {
        prof.data.children = v;
        scheduleLiveRun();
      },
    })
  );

  const row = document.createElement("div");
  row.className = "two-col-controls";
  row.appendChild(
    makeSegmentedField({
      label: "Jenis kelamin",
      options: SEX_OPTIONS,
      value: prof.data.sex,
      onChange: (v) => {
        prof.data.sex = v;
        scheduleLiveRun();
      },
    })
  );
  row.appendChild(
    makeSegmentedField({
      label: "Status merokok",
      options: SMOKER_OPTIONS,
      value: prof.data.smoker,
      riskValue: "yes",
      onChange: (v) => {
        prof.data.smoker = v;
        renderTabs();
        scheduleLiveRun();
      },
    })
  );
  activeFieldsContainer.appendChild(row);

  const regField = document.createElement("div");
  regField.className = "field";
  const regLabel = document.createElement("label");
  regLabel.className = "field-label";
  regLabel.id = "active-region-label";
  regLabel.setAttribute("for", "active-region");
  regLabel.textContent = "Wilayah AS";
  regField.append(
    regLabel,
    createCustomSelect({
      id: "active-region",
      labelId: "active-region-label",
      options: REGION_OPTIONS,
      value: prof.data.region,
      onChange: (v) => {
        prof.data.region = v;
        scheduleLiveRun();
      },
    })
  );
  activeFieldsContainer.appendChild(regField);
}

activeNameInput.addEventListener("input", () => {
  const prof = getActiveProfile();
  prof.name = activeNameInput.value;
  renderTabs();
  if (latestRows.length > 0) {
    const match = latestRows.find((r) => r.id === prof.id);
    if (match) {
      match.name = prof.name.trim() || (prof.isBaseline ? "Profil awal" : "Profil");
      renderVisualsAndTable(latestRows, "");
    }
  }
});

saveActiveBtn.addEventListener("click", () => {
  const prof = getActiveProfile();
  const cleanName = (prof.name || "").trim().slice(0, 40) || "Profil tanpa nama";
  const cleanData = sanitizeData(prof.data);
  const idx = state.saved.findIndex((s) => s.name.toLowerCase() === cleanName.toLowerCase());
  if (idx >= 0) {
    state.saved[idx] = { ...state.saved[idx], name: cleanName, data: cleanData };
    showStatus("Profil diperbarui di Tersimpan.");
  } else {
    state.saved.push({ id: nextSavedId(), name: cleanName, data: cleanData });
    showStatus("Profil disimpan.");
  }
  persistSavedProfiles();
  renderSavedProfiles();
});

dupActiveBtn.addEventListener("click", () => {
  if (state.profiles.length - 1 >= MAX_COMPARE_PROFILES) return;
  const prof = getActiveProfile();
  const copy = {
    id: nextId(),
    name: `${(prof.name || "Profil").trim()} 2`.slice(0, 40),
    isBaseline: false,
    data: { ...prof.data },
  };
  state.profiles.push(copy);
  state.activeId = copy.id;
  renderTabs();
  renderActiveEditor();
  scheduleLiveRun();
});

delActiveBtn.addEventListener("click", () => {
  const prof = getActiveProfile();
  if (prof.isBaseline || state.profiles.length <= 2) return;
  state.profiles = state.profiles.filter((p) => p.id !== prof.id);
  state.activeId = state.profiles[0].id;
  renderTabs();
  renderActiveEditor();
  scheduleLiveRun();
});

addProfileBtn.addEventListener("click", () => {
  if (state.profiles.length - 1 >= MAX_COMPARE_PROFILES) return;
  const base = getBaseline();
  const created = {
    id: nextId(),
    name: nextProfileName(state.profiles.length - 1),
    isBaseline: false,
    data: { ...base.data },
  };
  state.profiles.push(created);
  state.activeId = created.id;
  renderTabs();
  renderActiveEditor();
  scheduleLiveRun();
});

// Visualizations
function highlightActiveRow() {
  tableBodyEl.querySelectorAll("tr").forEach((tr) => {
    tr.classList.toggle("is-active-row", tr.getAttribute("data-row-id") === state.activeId);
  });
}

function selectProfileById(id) {
  state.activeId = id;
  renderTabs();
  renderActiveEditor();
  highlightActiveRow();
}

function renderKpis(rows) {
  kpiStripEl.replaceChildren();
  const sorted = [...rows].sort((a, b) => a.cost - b.cost);
  const low = sorted[0];
  const high = sorted[sorted.length - 1];
  const spread = high.cost - low.cost;
  const spreadPct = low.cost > 0 ? (spread / low.cost) * 100 : 0;

  const items = [
    { label: "Terendah", value: usd.format(low.cost), sub: low.name, cls: "is-down" },
    { label: "Tertinggi", value: usd.format(high.cost), sub: high.name, cls: high.cost > rows[0].cost ? "is-up" : "" },
    { label: "Rentang biaya", value: usd.format(spread), sub: `${pctFmt.format(spreadPct)}% beda`, cls: "" },
  ];

  for (const item of items) {
    const card = document.createElement("div");
    card.className = "kpi-card";
    const lbl = document.createElement("span");
    lbl.className = "caption";
    lbl.textContent = item.label;
    const val = document.createElement("span");
    val.className = `kpi-value ${item.cls}`;
    val.textContent = item.value;
    const sub = document.createElement("span");
    sub.className = "caption";
    sub.textContent = item.sub;
    card.append(lbl, val, sub);
    kpiStripEl.appendChild(card);
  }
}

function renderBarChart(rows) {
  barChartEl.replaceChildren();
  const maxCost = Math.max(...rows.map((r) => r.cost), 1);
  const basePct = Math.round((rows[0].cost / maxCost) * 100);

  for (const row of rows) {
    const item = document.createElement("div");
    item.className = "vbar-row";
    item.addEventListener("click", () => selectProfileById(row.id));

    const name = document.createElement("span");
    name.className = "vbar-name";
    name.textContent = row.name;

    const track = document.createElement("div");
    track.className = "vbar-track";

    const fill = document.createElement("div");
    fill.className = "vbar-fill";
    if (!row.isBaseline && row.delta > 0.5) fill.classList.add("is-up");
    else if (!row.isBaseline && row.delta < -0.5) fill.classList.add("is-down");
    fill.style.width = `${Math.max(4, Math.round((row.cost / maxCost) * 100))}%`;

    const ref = document.createElement("span");
    ref.className = "vbar-ref";
    ref.style.left = `${basePct}%`;
    track.append(fill, ref);

    const val = document.createElement("span");
    val.className = "vbar-val";
    val.textContent = usd.format(row.cost);

    item.append(name, track, val);
    barChartEl.appendChild(item);
  }
}

function renderDeltaChart(rows) {
  deltaChartEl.replaceChildren();
  const others = rows.filter((r) => !r.isBaseline);
  const maxAbs = Math.max(...others.map((r) => Math.abs(r.delta)), 1);

  for (const row of rows) {
    const item = document.createElement("div");
    item.className = "dbar-row";
    item.addEventListener("click", () => selectProfileById(row.id));

    const name = document.createElement("span");
    name.className = "vbar-name";
    name.textContent = row.name;

    const track = document.createElement("div");
    track.className = "dbar-track";
    const zero = document.createElement("span");
    zero.className = "dbar-zero";
    track.appendChild(zero);

    const val = document.createElement("span");
    val.className = "dbar-val";

    if (row.isBaseline || Math.abs(row.delta) < 1) {
      val.classList.add("is-flat");
      val.textContent = row.isBaseline ? "Acuan" : usd.format(0);
    } else {
      const halfPct = Math.max(4, (Math.abs(row.delta) / maxAbs) * 50);
      const fill = document.createElement("div");
      fill.className = "dbar-fill";
      if (row.delta > 0) {
        fill.classList.add("is-up");
        fill.style.left = "50%";
        fill.style.width = `${halfPct}%`;
        val.classList.add("is-up");
      } else {
        fill.classList.add("is-down");
        fill.style.left = `${50 - halfPct}%`;
        fill.style.width = `${halfPct}%`;
        val.classList.add("is-down");
      }
      track.appendChild(fill);
      val.textContent = formatSignedUsd(row.delta, true);
    }

    item.append(name, track, val);
    deltaChartEl.appendChild(item);
  }
}

function renderScatterChart(rows) {
  scatterChartEl.replaceChildren();
  const W = 680;
  const H = 236;
  const pad = { top: 30, right: 32, bottom: 38, left: 68 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const minBmi = 16;
  const maxBmi = 53;
  const maxCostRaw = Math.max(...rows.map((r) => r.cost), 10000);
  const maxCost = Math.ceil(maxCostRaw / 10000) * 10000;

  const xOf = (bmi) => pad.left + ((bmi - minBmi) / (maxBmi - minBmi)) * plotW;
  const yOf = (cost) => pad.top + plotH - (cost / maxCost) * plotH;

  const svg = makeSvgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "scatter-svg", role: "img", "aria-label": "Grafik posisi BMI terhadap estimasi biaya tahunan" });

  // Horizontal grid lines + Y labels
  const ticks = 4;
  for (let i = 0; i <= ticks; i += 1) {
    const val = (maxCost / ticks) * i;
    const y = yOf(val);
    svg.appendChild(makeSvgEl("line", { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: "#ebefed", "stroke-width": 1 }));
    const txt = makeSvgEl("text", {
      x: pad.left - 10,
      y: y + 4,
      "text-anchor": "end",
      fill: "#566660",
      "font-size": 11,
      "font-family": "IBM Plex Sans, sans-serif",
    });
    txt.textContent = val === 0 ? "0" : `${Math.round(val / 1000)}k`;
    svg.appendChild(txt);
  }

  // X ticks
  for (const bmiTick of [16, 20, 25, 30, 35, 40, 45, 53]) {
    const x = xOf(bmiTick);
    const txt = makeSvgEl("text", {
      x,
      y: H - 14,
      "text-anchor": "middle",
      fill: "#566660",
      "font-size": 11,
      "font-family": "IBM Plex Sans, sans-serif",
    });
    txt.textContent = String(bmiTick);
    svg.appendChild(txt);
  }

  // WHO BMI 30 threshold line (label placed cleanly above plot area)
  const x30 = xOf(30);
  svg.appendChild(makeSvgEl("line", {
    x1: x30, y1: pad.top - 4, x2: x30, y2: pad.top + plotH,
    stroke: "#b88a44", "stroke-width": 1.3, "stroke-dasharray": "4 4",
  }));
  const lbl30 = makeSvgEl("text", {
    x: x30, y: 14, "text-anchor": "middle",
    fill: "#8a5308", "font-size": 10.5, "font-family": "IBM Plex Sans, sans-serif",
  });
  lbl30.textContent = "Batas obesitas (BMI 30)";
  svg.appendChild(lbl30);

  // Axis label
  const xAxisLbl = makeSvgEl("text", {
    x: pad.left + plotW / 2, y: H - 1,
    "text-anchor": "middle", fill: "#566660", "font-size": 10.5, "font-family": "IBM Plex Sans, sans-serif",
  });
  xAxisLbl.textContent = "BMI (kg/m²)";
  svg.appendChild(xAxisLbl);

  const yAxisLbl = makeSvgEl("text", {
    x: 14, y: pad.top + plotH / 2,
    "text-anchor": "middle", fill: "#566660", "font-size": 10.5, "font-family": "IBM Plex Sans, sans-serif",
    transform: `rotate(-90 14 ${pad.top + plotH / 2})`,
  });
  yAxisLbl.textContent = "USD / tahun";
  svg.appendChild(yAxisLbl);

  // Connector lines from baseline to each profile
  const baseRow = rows[0];
  for (const row of rows.slice(1)) {
    svg.appendChild(makeSvgEl("line", {
      x1: xOf(baseRow.profile.bmi),
      y1: yOf(baseRow.cost),
      x2: xOf(row.profile.bmi),
      y2: yOf(row.cost),
      stroke: "#d5ddd8",
      "stroke-width": 1.2,
      "stroke-dasharray": "3 3",
    }));
  }

  // Plot points with clean direct labels
  for (const row of rows) {
    const cx = xOf(row.profile.bmi);
    const cy = yOf(row.cost);
    const color = row.isBaseline ? "#145b4a" : (row.profile.smoker === "yes" ? "#a8283b" : "#126a50");

    if (row.isBaseline) {
      svg.appendChild(makeSvgEl("circle", { cx, cy, r: 11, fill: "rgba(20,91,74,0.14)" }));
    }

    const pt = makeSvgEl("circle", {
      cx, cy, r: row.isBaseline ? 6.5 : 6,
      fill: color, stroke: "#ffffff", "stroke-width": 2, class: "scatter-point",
    });
    const title = makeSvgEl("title");
    title.textContent = `${row.name}: BMI ${row.profile.bmi}, ${usdExact.format(row.cost)}`;
    pt.appendChild(title);
    pt.addEventListener("click", () => selectProfileById(row.id));
    svg.appendChild(pt);

    const placeLeft = cx > W - pad.right - 95 || (row.profile.bmi >= 26 && row.profile.bmi <= 30.2);
    const anchor = placeLeft ? "end" : "start";
    const dx = placeLeft ? -10 : 10;
    const dy = cy < pad.top + 18 ? 14 : -7;
    const lbl = makeSvgEl("text", {
      x: cx + dx, y: cy + dy,
      "text-anchor": anchor,
      fill: "#162621", "font-size": 11, "font-weight": 500, "font-family": "IBM Plex Sans, sans-serif",
    });
    lbl.textContent = row.name;
    svg.appendChild(lbl);
  }

  scatterChartEl.appendChild(svg);
}

function buildAttrLine(profileData, baseData, compare) {
  const p = document.createElement("p");
  p.className = "attr-line";
  const parts = [
    { key: "age", text: `${profileData.age} thn` },
    { key: "bmi", text: `BMI ${profileData.bmi}` },
    { key: "children", text: `${profileData.children} anak` },
    { key: "sex", text: SEX_LABEL[profileData.sex] },
    { key: "smoker", text: SMOKER_FULL[profileData.smoker] },
    { key: "region", text: REGION_LABEL[profileData.region] },
  ];
  parts.forEach((part, idx) => {
    if (idx > 0) p.appendChild(document.createTextNode(", "));
    const s = document.createElement("span");
    if (compare && String(baseData[part.key]) !== String(profileData[part.key])) {
      s.className = "attr-changed";
    }
    s.textContent = part.text;
    p.appendChild(s);
  });
  return p;
}

function renderTable(rows) {
  tableBodyEl.replaceChildren();
  const baseData = rows[0].profile;
  for (const row of rows) {
    const tr = document.createElement("tr");
    tr.setAttribute("data-row-id", row.id);
    if (row.id === state.activeId) tr.className = "is-active-row";
    tr.addEventListener("click", () => selectProfileById(row.id));

    const tdName = document.createElement("td");
    const n = document.createElement("span");
    n.className = "table-profile-name";
    n.textContent = row.name;
    tdName.appendChild(n);
    if (row.isBaseline) {
      const r = document.createElement("span");
      r.className = "caption table-profile-role";
      r.textContent = "Acuan";
      tdName.appendChild(r);
    }

    const tdAttr = document.createElement("td");
    tdAttr.appendChild(buildAttrLine(row.profile, baseData, !row.isBaseline));

    const tdCost = document.createElement("td");
    tdCost.className = "num-text num-strong";
    tdCost.textContent = usdExact.format(row.cost);

    const tdDelta = document.createElement("td");
    tdDelta.className = "num-text";
    if (row.isBaseline || Math.abs(row.delta) < 0.005) {
      tdDelta.classList.add("delta-flat");
      tdDelta.textContent = row.isBaseline ? "Acuan" : usdExact.format(0);
    } else {
      tdDelta.classList.add(row.delta > 0 ? "delta-up" : "delta-down");
      tdDelta.textContent = formatSignedUsd(row.delta, false);
    }

    const tdPct = document.createElement("td");
    tdPct.className = "num-text";
    if (row.isBaseline || Math.abs(row.delta) < 0.005) {
      tdPct.classList.add("delta-flat");
      tdPct.textContent = "0,0%";
    } else {
      tdPct.classList.add(row.delta > 0 ? "delta-up" : "delta-down");
      tdPct.textContent = formatSignedPct(row.delta, row.baseCost);
    }

    tr.append(tdName, tdAttr, tdCost, tdDelta, tdPct);
    tableBodyEl.appendChild(tr);
  }
}

function renderVisualsAndTable(rows, modelName) {
  if (modelName) {
    modelCaptionEl.textContent = `Model aktif: ${modelName}`;
  }
  tableMetaEl.textContent = `${rows.length} profil - klik baris untuk edit`;
  renderKpis(rows);
  renderBarChart(rows);
  renderDeltaChart(rows);
  renderScatterChart(rows);
  renderTable(rows);
}

// API Runner
async function runComparisons({ saveSimulation = false } = {}) {
  if (activeController) activeController.abort();
  const controller = new AbortController();
  activeController = controller;
  const reqRev = ++revision;

  if (saveSimulation) {
    submitBtn.disabled = true;
    showStatus("Menyimpan ke MLflow...");
  }

  try {
    const base = getBaseline();
    const basePayload = sanitizeData(base.data);
    const others = state.profiles.slice(1);
    const rows = [];
    let modelName = "";

    for (let i = 0; i < others.length; i += 1) {
      const target = others[i];
      const targetPayload = sanitizeData(target.data);

      const response = await fetch("/api/compare/insurance", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          save_simulation: saveSimulation,
          profile_a: basePayload,
          profile_b: targetPayload,
        }),
      });

      if (!response.ok) {
        const body = await response.json().catch(() => null);
        throw new Error(typeof body?.detail === "string" ? body.detail : "Gagal terhubung ke layanan lokal.");
      }

      const data = await response.json();
      if (reqRev !== revision) return;

      if (i === 0) {
        modelName = data.model || "";
        rows.push({
          id: base.id,
          name: base.name.trim() || "Profil awal",
          isBaseline: true,
          profile: basePayload,
          cost: Number(data.cost_a),
          baseCost: Number(data.cost_a),
          delta: 0,
        });
      }

      rows.push({
        id: target.id,
        name: target.name.trim() || `Profil ${i + 2}`,
        isBaseline: false,
        profile: targetPayload,
        cost: Number(data.cost_b),
        baseCost: Number(data.cost_a),
        delta: Number(data.delta_b_minus_a),
      });
    }

    if (reqRev === revision) {
      latestRows = rows;
      renderVisualsAndTable(rows, modelName);
      if (saveSimulation) showStatus("Tercatat di MLflow.");
    }
  } catch (err) {
    if (err.name === "AbortError") return;
    if (reqRev === revision) {
      showStatus(err.message || "Gagal menghitung perbandingan.", true);
    }
  } finally {
    if (reqRev === revision) {
      submitBtn.disabled = false;
      activeController = null;
    }
  }
}

function scheduleLiveRun() {
  window.clearTimeout(liveTimer);
  liveTimer = window.setTimeout(() => {
    runComparisons({ saveSimulation: false });
  }, 180);
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  window.clearTimeout(liveTimer);
  runComparisons({ saveSimulation: true });
});

// Initial mount
renderSavedProfiles();
renderTabs();
renderActiveEditor();
runComparisons({ saveSimulation: false });
