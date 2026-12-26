const form = document.querySelector("#profiles");
const attribute = document.querySelector("#attribute");
const alternative = document.querySelector("#alternative");
const result = document.querySelector("#result");
const usd = new Intl.NumberFormat("id-ID", { style: "currency", currency: "USD" });

function updateAlternative() {
  const name = attribute.value;
  const base = form.elements[name];
  alternative.parentElement.hidden = name === "smoker";
  alternative.disabled = name === "smoker";
  if (name !== "smoker") {
    alternative.parentElement.firstChild.textContent = name === "age" ? "Usia pembanding (tahun)" : "BMI pembanding (kg/m²)";
    for (const prop of ["min", "max", "step"]) alternative[prop] = base[prop];
    alternative.value = name === "age" ? 51 : 24.5;
  }
}
attribute.addEventListener("change", updateAlternative);
let revision = 0;
form.addEventListener("input", () => { revision++; result.textContent = ""; });
form.addEventListener("submit", async event => {
  event.preventDefault();
  const request = ++revision;
  const profile = Object.fromEntries(new FormData(form));
  for (const key of ["age", "bmi", "children"]) profile[key] = Number(profile[key]);
  const key = attribute.value;
  const value = key === "smoker" ? (profile.smoker === "yes" ? "no" : "yes") : Number(alternative.value);
  result.textContent = "Menghitung…";
  try {
    const response = await fetch("/api/compare/insurance", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({save_simulation: true, profile_a: profile, profile_b: {...profile, [key]: value}})});
    if (!response.ok) throw new Error();
    const data = await response.json();
    if (request === revision) result.textContent = `Profil awal ${usd.format(data.cost_a)} · Profil pembanding ${usd.format(data.cost_b)} · Selisih ${usd.format(data.delta_b_minus_a)}`;
  } catch {
    if (request === revision) result.textContent = "Perhitungan gagal. Periksa koneksi ke layanan lokal dan coba lagi.";
  }
});
