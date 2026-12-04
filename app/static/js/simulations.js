import { byId, chart, hourLabel, inputFields, number, request, showError, stats, table } from "./app.js";

const form = byId("compare-form");
const status = byId("compare-status");
const submit = form.querySelector("button[type=submit]");
let pending;

function input(caseId) {
  return Object.fromEntries(inputFields.map((key) => {
    const field = form.elements.namedItem(`${caseId}-${key}`);
    return [key, key === "operating" ? field.value === "true" : field.valueAsNumber];
  }));
}

function setInput(caseId, values) {
  for (const key of inputFields) form.elements.namedItem(`${caseId}-${key}`).value = values[key];
}

function render(data) {
  const [a, b] = data.cases;
  byId("compare-results").hidden = false;
  stats(byId("compare-stats"), [
    [`Skenario A · ${hourLabel(a.input.hour)}`, `${number(a.prediction)} sewa/jam`],
    [`Skenario B · ${hourLabel(b.input.hour)}`, `${number(b.prediction)} sewa/jam`],
    ["Selisih B − A", `${data.difference > 0 ? "+" : ""}${number(data.difference)} sewa/jam`],
  ]);
  const summary = data.difference > 0 ? "Skenario B menghasilkan estimasi lebih tinggi."
    : data.difference < 0 ? "Skenario B menghasilkan estimasi lebih rendah."
    : "Estimasi kedua skenario sama pada jam yang dipilih.";
  const inputs = { hour: "jam", temperature: "suhu", humidity: "kelembapan", rainfall: "curah hujan", operating: "status layanan" };
  const changed = inputFields.filter((key) => a.input[key] !== b.input[key]).map((key) => inputs[key]);
  const explanation = changed.length
    ? ` Perbedaan masukan mencakup ${new Intl.ListFormat("id-ID").format(changed)}.`
    : "";
  byId("compare-interpretation").textContent = summary + explanation;

  const warning = data.cases.flatMap((item, i) => item.warnings.map((text) => `Skenario ${"AB"[i]} · ${text}`));
  byId("compare-warning").textContent = warning.join(" ");
  byId("compare-warning").hidden = !warning.length;
  table(byId("compare-detail"), ["Skenario", "Status layanan", "Aturan dominan", "Puncak profil", "Jejak inferensi"], data.cases.map((item, i) => {
    const link = document.createElement("a");
    link.className = "table-link";
    link.href = `/?${new URLSearchParams(item.input)}`;
    link.textContent = `Lihat perhitungan ${"AB"[i]}`;
    return ["AB"[i], item.input.operating ? "Buka" : "Tutup", item.dominant_rule ?? "—",
      item.peak_hour === null ? "—" : `${hourLabel(item.peak_hour)} · ${number(item.profile[item.peak_hour])} sewa/jam`, link];
  }));

  const traces = data.cases.flatMap((item, i) => {
    const color = i ? "#a66a26" : "#386a9e";
    const name = `Skenario ${"AB"[i]}`;
    return [
      { name, x: data.hours, y: item.profile, mode: "lines", legendgroup: name,
        line: { color, width: 3, dash: i ? "dash" : "solid" },
        hovertemplate: "%{x}:00 · %{y:.2f} penyewaan/jam<extra>%{fullData.name}</extra>" },
      { name, x: [item.input.hour], y: [item.prediction], mode: "markers", legendgroup: name,
        marker: { color, size: 11, symbol: i ? "diamond" : "circle", line: { color: "white", width: 1 } },
        hovertemplate: "%{x}:00 · %{y:.2f} penyewaan/jam<extra>%{fullData.name}</extra>", showlegend: false },
    ];
  });
  chart("compare-chart", traces, {
    xaxis: { title: { text: "Jam Seoul" }, dtick: 2, range: [-0.5, 23.5] },
    yaxis: { title: { text: "Penyewaan/jam" }, rangemode: "tozero" },
  });
}

function edited() {
  pending?.abort();
  submit.disabled = false;
  status.classList.remove("error");
  status.textContent = "Masukan berubah. Jalankan perbandingan untuk memperbarui hasil.";
}

async function run() {
  if (!form.reportValidity()) return;
  pending?.abort();
  const current = pending = new AbortController();
  submit.disabled = true;
  status.classList.remove("error");
  status.textContent = "Menghitung kedua skenario…";
  try {
    const data = await request("/api/compare", { cases: [input("A"), input("B")] }, current.signal);
    if (current.signal.aborted) return;
    render(data);
    status.textContent = "";
  } catch (error) {
    if (!current.signal.aborted) showError(error, status);
  } finally {
    if (pending === current) submit.disabled = false;
  }
}

form.addEventListener("submit", (event) => { event.preventDefault(); run(); });
form.addEventListener("input", edited);
form.addEventListener("reset", () => setTimeout(run));
byId("copy-a").addEventListener("click", () => { setInput("B", input("A")); edited(); });

const query = new URLSearchParams(location.search);
if (inputFields.every((key) => query.has(key))) {
  const values = Object.fromEntries(inputFields.map((key) => [key, query.get(key)]));
  setInput("A", values);
}
run();
