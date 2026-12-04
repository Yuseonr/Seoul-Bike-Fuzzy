import { byId, featureLabel, formula, options, precise, request, showError, stats, table } from "./app.js";

try {
  let input;
  try { input = JSON.parse(localStorage.getItem("seoul-bike-scenario")); } catch { input = null; }
  const [model, sample] = await Promise.all([
    request("/api/model"), request("/api/observations?date=2018-10-15"),
  ]);
  const reference = sample.observations.find((row) => row.hour === 17);
  const usedReference = !input;
  const { hour, temperature, humidity, rainfall, operating } = input || reference;
  const trace = await request("/api/infer", { hour, temperature, humidity, rainfall, operating });
  const names = model.rule_names;
  const features = model.feature_names.map(featureLabel);
  const c = model.config;
  stats(byId("config"), [
    ["Aturan", c.k], ["Pengabur m", precise(c.m)], ["Lebar γ", precise(c.width)], ["Ridge λ", precise(c.alpha)],
    ["Benih acak", c.seed], ["Maksimum iterasi", c.max_iter], ["Toleransi", c.tol.toExponential()], ["Stabilisasi ε", c.epsilon.toExponential()],
  ]);
  table(byId("rules"), ["Aturan", "Profil", ...features, "Keluaran"],
    names.map((id, i) => [id, model.profiles[i], ...model.feature_centers[i].map((v) => precise(v, 3)), `Consequent ${id}`]));
  table(byId("theta"), ["Aturan", "Intercept", ...features],
    model.theta.map((row, i) => [names[i], ...row.map((v) => precise(v, 4))]));
  table(byId("standardization"), ["Fitur", "Rata-rata", "Skala"],
    features.map((name, i) => [name, precise(model.scaler_mean[i], 8), precise(model.scaler_scale[i], 8)]));
  options(byId("parameter-rule"), names.map((id, i) => [i, id]));
  byId("parameter-rule").value = String(trace.rules.reduce((best, rule, i) => rule.weight > trace.rules[best].weight ? i : best, 0));
  byId("consequent-source").textContent = usedReference
    ? "Substitusi menggunakan preset kasus laporan."
    : "Substitusi menggunakan kondisi inferensi terakhir.";
  const z = trace.transformation.z;
  const fmt = (n) => Number(n.toPrecision(6)).toString();
  function antecedent() {
    const original = byId("scale").value === "feature";
    const center = original ? model.feature_centers : model.centers;
    const width = original ? model.feature_width : model.effective_width;
    table(byId("antecedent"), ["Aturan", "Fitur", "Pusat", "Dispersi dasar", "Lebar efektif"],
      names.flatMap((id, i) => features.map((feature, j) => [
        id, feature, precise(center[i][j], 6),
        precise(model.spread[i][j] * (original ? model.scaler_scale[j] : 1), 6), precise(width[i][j], 6),
      ])));
  }
  function consequent() {
    const i = Number(byId("parameter-rule").value);
    const [intercept, ...slopes] = model.theta[i];
    const terms = slopes.map((slope, j) => `+(${fmt(slope)})(${fmt(z[j])})`).join("");
    formula("equation", String.raw`f_{${i + 1}}(z)\approx${fmt(intercept)}${terms}\approx${fmt(trace.rules[i].consequent)}`);
  }
  formula("ridge", String.raw`\Phi_i=[\alpha_{i1}B_i,\ldots,\alpha_{i5}B_i],\qquad (\Phi^T\Phi+\lambda P+\varepsilon I)\hat\theta=\Phi^Ty`);
  table(byId("design"), ["Blok", "α × 1", ...features],
    trace.rules.map(({ id, weight }) => [id, ...[1, ...z].map((value) => precise(weight * value, 7))]));
  byId("scale").addEventListener("change", antecedent);
  byId("parameter-rule").addEventListener("change", consequent);
  antecedent();
  consequent();
} catch (error) {
  showError(error);
}
