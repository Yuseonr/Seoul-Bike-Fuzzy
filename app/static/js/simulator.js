import { byId, chart, colors, dashes, featureLabel, formula, hourLabel, integer, localTime, number, options, precise, request, showError, stats, subsets, table } from "./app.js";

const form = byId("simulator");
const fields = ["hour", "temperature", "humidity", "rainfall"];
const initial = JSON.parse(byId("initial").textContent);
const status = byId("request-status");
const submit = form.querySelector("button[type=submit]");
const observations = new Map();
let historicalId;
let inference;
let dateRequest;
let weatherRequest;
let liveWeather;
let currentMode = false;
const weatherStatus = byId("weather-status");
const weatherButton = byId("current-weather");

function seoulHour() {
  const time = new Intl.DateTimeFormat("en-GB", { timeZone: "Asia/Seoul", hour: "2-digit", hourCycle: "h23" });
  return Number(time.format(new Date()));
}

function showSeoulClock() {
  const time = new Intl.DateTimeFormat("id-ID", {
    timeZone: "Asia/Seoul", dateStyle: "long", timeStyle: "short", hourCycle: "h23",
  });
  byId("seoul-clock").textContent = `${time.format(new Date())} KST`;
}

function resetWeather() {
  weatherRequest?.abort();
  weatherButton.disabled = false;
  liveWeather = undefined;
  currentMode = false;
  weatherStatus.textContent = "";
  weatherStatus.classList.remove("error");
}
let selectionVersion = 0;
let result;
let model;

function apply(values, timestamp) {
  for (const key of fields) {
    byId(key).value = values[key];
    form.querySelector(`[data-slider="${key}"]`).value = values[key];
  }
  byId("operating").value = String(values.operating);
  historicalId = timestamp;
  byId("historical").hidden = true;
}

function markEdited(keepWeather = false) {
  if (!keepWeather) {
    const retainCurrent = currentMode && byId("hour").valueAsNumber === seoulHour();
    resetWeather();
    currentMode = retainCurrent;
    if (retainCurrent) weatherStatus.textContent = "Jam Seoul dengan cuaca manual.";
  }
  selectionVersion += 1;
  inference?.abort();
  submit.disabled = false;
  historicalId = undefined;
  byId("preset").value = "";
  byId("observations").value = "";
  byId("historical").hidden = true;
  byId("historical-context").hidden = true;
  status.classList.remove("error");
  status.textContent = "Masukan berubah. Hitung estimasi untuk memperbarui hasil.";
}

async function loadDate(date) {
  dateRequest?.abort();
  const current = dateRequest = new AbortController();
  const data = await request(`/api/observations?scope=all&date=${encodeURIComponent(date)}`, undefined, current.signal);
  if (current !== dateRequest) return false;
  for (const item of data.observations) observations.set(item.timestamp, item);
  options(byId("observations"), [["", "Pilih jam"], ...data.observations.map((item) => [
    item.timestamp, `${item.timestamp.slice(11, 16)} · ${item.operating ? "Buka" : "Tutup"}`,
  ])]);
  return true;
}

function gaussian() {
  if (!result) return;
  const feature = Number(byId("feature").value);
  const logRain = feature === 5;
  const j = logRain ? 4 : feature;
  const curve = result.fuzzification.curves[j];
  const x = logRain ? curve.x.map(Math.log1p) : curve.x;
  const active = logRain ? result.transformation.x[j] : curve.active;
  const axis = logRain ? "ln(1+R)" : curve.label;
  const traces = result.rules.flatMap(({ id }, i) => {
    const context = `${id} · pusat ${precise(curve.center[i])} · lebar ${precise(curve.width[i])}${j === 4 ? " (skala log)" : ""}`;
    const hovertemplate = `${context}<br>${axis} %{x:.4f}<br>μ %{y:.5g}<extra></extra>`;
    return [
      { x, y: curve.mu[i], name: id, legendgroup: id, mode: "lines", line: { color: colors[i], dash: dashes[i] }, hovertemplate },
      { x: [active], y: [result.fuzzification.gaussian_mu[i][j]], showlegend: false, legendgroup: id,
        mode: "markers", marker: { size: 9, color: colors[i], line: { color: "white", width: 1 } }, hovertemplate },
    ];
  });
  chart("gaussian", traces, {
    xaxis: { title: { text: axis } }, yaxis: { title: { text: "Membership μ" }, range: [-0.025, 1.04] },
    shapes: [{ type: "line", x0: active, x1: active, y0: 0, y1: 1, yref: "paper", line: { color: "#586b63", dash: "dot" } }],
  });
}

function renderTrace() {
  if (!result) return;
  const i = Number(byId("rule").value);
  const j = Math.min(4, Number(byId("feature").value));
  const { x, z } = result.transformation;
  const { gaussian_mu: mu, effective_width: width } = result.fuzzification;
  const { rules, aggregation: agg, clustering } = result;
  const rule = rules[i];
  const fmt = (n) => Number(n.toPrecision(6)).toString();
  const tex = (parts, ...values) => String.raw({ raw: parts.raw }, ...values);
  const transformLabels = model.feature_names.map(featureLabel);
  formula("transform-formula", tex`z_j=\frac{x_j-b_j}{t_j},\quad z_{${j + 1}}\approx\frac{${fmt(x[j])}-(${fmt(model.scaler_mean[j])})}{${fmt(model.scaler_scale[j])}}=${fmt(z[j])}`);
  formula("fuzzy-formula", tex`\mu_{${i + 1},${j + 1}}=\exp\left[-\frac12\left(\frac{${fmt(z[j])}-(${fmt(model.centers[i][j])})}{${fmt(width[i][j])}}\right)^2\right]\approx${fmt(mu[i][j])}`);
  const rawSum = rules.reduce((sum, r) => sum + r.raw_w, 0);
  const normalized = rawSum > 0
    ? tex`\frac{${fmt(rule.raw_w)}}{${fmt(rawSum)}}`
    : tex`\operatorname{softmax}(\log w)_{${i + 1}}`;
  formula("firing-formula", tex`w_{${i + 1}}=\prod_j\mu_{${i + 1},j},\quad \alpha_{${i + 1}}\approx${normalized}\approx${fmt(rule.weight)}`);
  const [intercept, ...slopes] = model.theta[i];
  const terms = slopes.map((slope, k) => tex`+(${fmt(slope)})(${fmt(z[k])})`).join("");
  formula("consequent-formula", tex`f_{${i + 1}}(z)\approx${fmt(intercept)}${terms}\approx${fmt(rule.consequent)},\quad q_{${i + 1}}\approx(${fmt(rule.weight)})(${fmt(rule.consequent)})\approx${fmt(rule.contribution)}`);
  formula("aggregate-formula", tex`y_{\mathrm{raw}}=\sum_{k=1}^{5}q_k\approx${fmt(agg.raw_prediction)},\quad \max(0,y_{\mathrm{raw}})\approx${fmt(agg.clipped_prediction)},\quad \hat y\approx${fmt(agg.prediction)}`);

  table(byId("transform-table"), ["Fitur", "Transformasi x", "Rata-rata", "Skala", "z"],
    transformLabels.map((key, k) => [key, ...[x[k], model.scaler_mean[k], model.scaler_scale[k], z[k]].map((n) => precise(n, 6))]));
  table(byId("fuzzy-table"), ["Aturan", ...transformLabels],
    rules.map(({ id }, k) => [id, ...mu[k].map((n) => precise(n))]));
  table(byId("firing-table"), ["Aturan", "Jarak kuadrat", "Membership FCM", "Aktivasi mentah", "Log aktivasi", "Bobot Sugeno"],
    rules.map((r, k) => [r.id, precise(clustering.distance[k]), precise(clustering.fcm_u[k]),
      r.underflow ? "Di bawah presisi" : precise(r.raw_w), precise(r.log_w), precise(r.weight)]));
  table(byId("consequent-table"), ["Aturan", "Bobot", "Consequent", "Kontribusi"],
    rules.map((r) => [r.id, precise(r.weight), number(r.consequent), number(r.contribution)]));
  stats(byId("aggregate-table"), [
    ["Jumlah kontribusi", number(agg.raw_prediction)], ["Setelah batas nol", number(agg.clipped_prediction)],
    ["Keputusan operasional", number(agg.prediction)],
  ]);
  const { curves, ...fuzzification } = result.fuzzification;
  byId("precision").textContent = JSON.stringify({ ...result, fuzzification }, null, 2);
}

function detailChart(id) {
  if (!result || !byId(id).closest("details").open) return;
  const names = model.rule_names;
  if (id === "fuzzy-chart") {
    chart(id, [{
      type: "heatmap", x: model.feature_names.map(featureLabel), y: names, z: result.fuzzification.gaussian_mu,
      zmin: 0, zmax: 1, colorscale: "Greens", hovertemplate: "%{y} · %{x}<br>μ %{z:.5f}<extra></extra>",
    }], { yaxis: { autorange: "reversed" } });
  } else {
    const rules = result.rules;
    chart(id, [{
      type: "bar", x: names, y: rules.map((r) => r.contribution),
      marker: { color: rules.map((r, i) => r.contribution < 0 ? "#A33D43" : colors[i]) },
      hovertemplate: "%{x} · %{y:.2f} penyewaan/jam<extra></extra>",
    }], { yaxis: { title: { text: "Kontribusi" } } });
  }
}

function display(data) {
  result = data;
  const { aggregation, historical, rules, input } = data;
  const dominant = rules.reduce((best, rule, index) => rule.weight > rules[best].weight ? index : best, 0);
  byId("prediction").textContent = number(aggregation.prediction);
  byId("service").textContent = input.operating ? "Layanan buka" : "Layanan tutup";
  byId("dominant").textContent = `${rules[dominant].id} · ${number(rules[dominant].weight * 100)}%`;
  byId("trace-note").hidden = input.operating;
  byId("activation-note").textContent = input.operating
    ? "Membership FCM mengukur kedekatan ke centroid. Bobot Sugeno menentukan kontribusi consequent."
    : "Simulasi hipotetis apabila layanan buka.";
  byId("historical").hidden = !historical;
  byId("historical-context").hidden = !historical;
  byId("historical-context").textContent = historical && historical.subset !== "test"
    ? "Observasi ini masuk data yang digunakan saat melatih model final."
    : historical ? "Observasi ini berasal dari data uji." : "";
  const origin = liveWeather ? `Open-Meteo · ${localTime(liveWeather.timestamp)} KST`
    : historical ? `Data ${subsets[historical.subset].toLowerCase()} · ${hourLabel(input.hour)} KST`
    : `${currentMode ? "Jam sekarang · cuaca manual" : "Skenario manual"} · ${hourLabel(input.hour)} KST`;
  byId("input-context").textContent = `${origin} · ${precise(input.temperature)} °C · RH ${precise(input.humidity)}% · hujan ${precise(input.rainfall)} mm`;
  byId("to-comparison").href = `/simulations?${new URLSearchParams(input)}`;
  if (historical) stats(byId("historical"), [
    ["Observasi Seoul", localTime(historical.timestamp)], ["Aktual", integer(historical.actual)],
    ["Residual", number(historical.residual)], ["Galat absolut", number(historical.absolute_error)],
  ]);
  byId("warnings").textContent = data.warnings.join(" ");
  byId("warnings").hidden = data.warnings.length === 0;
  status.textContent = input.operating ? "" : "Status tutup menetapkan keputusan akhir ke nol.";
  byId("rule").value = String(dominant);
  const names = model.rule_names;
  const bar = (name, x, opacity) => ({
    name, x, y: names, type: "bar", orientation: "h", marker: { color: colors, opacity },
    hovertemplate: "%{y} · %{x:.5f}<extra>%{fullData.name}</extra>",
  });
  chart("activation", [bar("Bobot Sugeno", rules.map((r) => r.weight), 1), bar("Membership FCM", data.clustering.fcm_u, 0.38)],
    { barmode: "group", legend: { orientation: "h", y: 1.15 }, xaxis: { range: [0, 1] }, yaxis: { autorange: "reversed" } });
  gaussian();
  renderTrace();
  detailChart("fuzzy-chart");
  detailChart("consequent-chart");
  try {
    localStorage.setItem("seoul-bike-scenario", JSON.stringify(input));
  } catch {
    // Inferensi tetap tersedia jika penyimpanan browser dibatasi.
  }
}

async function run() {
  if (!model || !form.reportValidity()) return;
  inference?.abort();
  const current = inference = new AbortController();
  const payload = Object.fromEntries(fields.map((key) => [key, byId(key).valueAsNumber]));
  payload.operating = byId("operating").value === "true";
  if (historicalId) payload.observation_id = historicalId;
  submit.disabled = true;
  status.classList.remove("error");
  status.textContent = "Menghitung estimasi…";
  try {
    const data = await request("/api/infer", payload, current.signal);
    if (!current.signal.aborted) display(data);
  } catch (error) {
    if (!current.signal.aborted) showError(error, status);
  } finally {
    if (current === inference) submit.disabled = false;
  }
}

async function selectObservation(timestamp) {
  const version = ++selectionVersion;
  resetWeather();
  inference?.abort();
  try {
    byId("date").value = timestamp.slice(0, 10);
    if (!observations.has(timestamp) || !Array.from(byId("observations").options).some((item) => item.value === timestamp)) {
      if (!await loadDate(timestamp.slice(0, 10))) return;
    }
    if (version !== selectionVersion) return;
    apply(observations.get(timestamp), timestamp);
    byId("observations").value = timestamp;
    await run();
  } catch (error) {
    if (version === selectionVersion && error.name !== "AbortError") showError(error, status);
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  run();
});
for (const key of fields) {
  const slider = form.querySelector(`[data-slider="${key}"]`);
  slider.addEventListener("input", () => { byId(key).value = slider.value; markEdited(); });
  byId(key).addEventListener("input", () => { slider.value = byId(key).value; markEdited(); });
}
byId("operating").addEventListener("change", () => markEdited(true));

byId("current-manual").addEventListener("click", () => {
  resetWeather();
  markEdited();
  currentMode = true;
  const hour = seoulHour();
  byId("hour").value = hour;
  form.querySelector('[data-slider="hour"]').value = hour;
  weatherStatus.textContent = "Jam Seoul sudah diisi. Sesuaikan cuaca dan status layanan, lalu hitung estimasi.";
  byId("temperature").focus();
});

weatherButton.addEventListener("click", async () => {
  resetWeather();
  markEdited();
  const current = weatherRequest = new AbortController();
  weatherButton.disabled = true;
  weatherStatus.textContent = "Memuat cuaca Seoul dari Open-Meteo…";
  try {
    const weather = await request("/api/weather", undefined, current.signal);
    if (current.signal.aborted) return;
    apply({ ...weather.input, operating: byId("operating").value === "true" });
    liveWeather = weather;
    currentMode = true;
    weatherStatus.textContent = `Open-Meteo · ${localTime(weather.timestamp)} KST. Curah hujan adalah akumulasi satu jam sebelumnya. Status layanan mengikuti pilihan Anda.`;
    await run();
  } catch (error) {
    if (!current.signal.aborted) showError(error, weatherStatus);
  } finally {
    if (weatherRequest === current) weatherButton.disabled = false;
  }
});
showSeoulClock();
setInterval(showSeoulClock, 15000);
byId("feature").addEventListener("change", () => { gaussian(); renderTrace(); });
byId("rule").addEventListener("change", renderTrace);
for (const id of ["fuzzy-chart", "consequent-chart"]) {
  byId(id).closest("details").addEventListener("toggle", () => detailChart(id));
}
byId("preset").addEventListener("change", (event) => {
  if (event.target.value) selectObservation(event.target.value);
  else markEdited();
});
byId("date").addEventListener("change", async (event) => {
  if (!event.target.checkValidity() || !event.target.value) return;
  try { await loadDate(event.target.value); } catch (error) {
    if (error.name !== "AbortError") showError(error, status);
  }
});
byId("observations").addEventListener("change", (event) => {
  const stamp = event.target.value;
  if (!stamp) { markEdited(); return; }
  byId("preset").value = Array.from(byId("preset").options).some((item) => item.value === stamp) ? stamp : "";
  selectObservation(stamp);
});
byId("reset").addEventListener("click", () => {
  byId("preset").value = initial.timestamp;
  selectObservation(initial.timestamp);
});

try {
  model = await request("/api/model");
  options(byId("rule"), model.rule_names.map((name, i) => [i, name]));
  const scenario = new URLSearchParams(location.search);
  if (scenario.has("observation")) {
    const stamp = scenario.get("observation");
    if (!/^\d{4}-\d{2}-\d{2}T\d{2}:00:00\+09:00$/.test(stamp)) throw new Error("Timestamp observasi tidak valid.");
    await selectObservation(stamp);
  } else if (fields.every((key) => scenario.has(key) && Number.isFinite(Number(scenario.get(key))))) {
    apply({ ...Object.fromEntries(fields.map((key) => [key, Number(scenario.get(key))])), operating: scenario.get("operating") !== "false" });
    await run();
  } else {
    byId("preset").value = initial.timestamp;
    await selectObservation(initial.timestamp);
  }
} catch (error) {
  showError(error, status);
}
