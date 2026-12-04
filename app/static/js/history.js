import { byId, chart, hourLabel, integer, localTime, number, precise, request, showError, stats, subsets, table } from "./app.js";

const form = byId("history-filters");
const status = byId("history-status");
let activeFilters = new URLSearchParams(new FormData(form));
let page = 1;
let pending;

function plotSummary(summary) {
  chart("history-hour", [{
    type: "bar", x: summary.by_hour.map((item) => item.hour), y: summary.by_hour.map((item) => item.average),
    customdata: summary.by_hour.map((item) => item.n), marker: { color: "#39836D" },
    hovertemplate: "Jam %{x}:00<br>Rata-rata %{y:.2f}<br>%{customdata} observasi<extra></extra>",
  }], { xaxis: { title: { text: "Jam Seoul" }, dtick: 3, range: [-0.6, 23.6] }, yaxis: { title: { text: "Penyewaan/jam" }, rangemode: "tozero" } });
  chart("history-month", [{
    type: "bar", x: summary.by_month.map((item) => item.month), y: summary.by_month.map((item) => item.rentals),
    customdata: summary.by_month.map((item) => item.n), marker: { color: "#4975A8" },
    hovertemplate: "%{x}<br>%{y} penyewaan<br>%{customdata} observasi<extra></extra>",
  }], { xaxis: { type: "category", tickmode: "auto", nticks: 6 }, yaxis: { title: { text: "Penyewaan" }, rangemode: "tozero" } });
}

function render(data, refreshSummary) {
  const { summary, rows } = data;
  page = data.page;
  byId("history-prev").disabled = page <= 1;
  byId("history-next").disabled = page >= data.pages;
  byId("history-page-label").textContent = summary.total
    ? `Halaman ${integer(page)} / ${integer(data.pages)} · ${integer(summary.total)} observasi`
    : "0 observasi";
  stats(byId("history-stats"), [
    ["Observasi", integer(summary.total)], ["Total penyewaan", integer(summary.rentals)],
    ["Rata-rata per jam", number(summary.average)], ["Jam dengan hujan", integer(summary.rain_hours)],
    ["Puncak per jam", summary.peak ? integer(summary.peak.actual) : "—"],
    ["Waktu puncak", summary.peak ? localTime(summary.peak.timestamp) : "—"],
  ]);
  table(byId("history-rows"), ["Waktu (KST)", "Bagian", "Aktual", "Suhu (°C)", "RH (%)", "Hujan (mm)", "Salju (cm)", "Musim", "Hari libur", "Layanan", "Inferensi"], rows.map((row) => {
    const link = document.createElement("a");
    link.className = "table-link";
    link.href = `/?${new URLSearchParams({ observation: row.timestamp })}`;
    link.textContent = "Prediksi";
    link.setAttribute("aria-label", `Prediksi ${row.date} pukul ${hourLabel(row.hour)}`);
    return [localTime(row.timestamp), subsets[row.subset], integer(row.actual), precise(row.temperature, 1),
      row.humidity, precise(row.rainfall, 1), precise(row.snowfall, 1), row.season,
      row.holiday ? "Ya" : "Tidak", row.operating ? "Buka" : "Tutup", link];
  }));
  if (refreshSummary) plotSummary(summary);
  status.textContent = summary.total ? "" : "Tidak ada observasi yang cocok. Ubah filter untuk memperluas hasil.";
}

async function load(refreshSummary = true) {
  pending?.abort();
  const current = pending = new AbortController();
  status.classList.remove("error");
  status.textContent = "Memuat observasi…";
  const params = new URLSearchParams(activeFilters);
  params.set("page", page);
  try {
    const data = await request(`/api/history?${params}`, undefined, current.signal);
    if (current.signal.aborted) return;
    render(data, refreshSummary);
    const download = new URLSearchParams(activeFilters);
    download.set("format", "csv");
    byId("download-history").href = `/api/history?${download}`;
  } catch (error) {
    if (!current.signal.aborted) showError(error, status);
  }
}

function applyFilters() {
  activeFilters = new URLSearchParams(new FormData(form));
  page = 1;
  load();
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  applyFilters();
});
form.addEventListener("reset", () => setTimeout(applyFilters));
byId("history-prev").addEventListener("click", () => { page -= 1; load(false); });
byId("history-next").addEventListener("click", () => { page += 1; load(false); });
load();
