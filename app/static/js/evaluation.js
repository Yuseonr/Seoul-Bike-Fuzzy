import { byId, chart, integer, localTime, number, options, precise, request, sequential, showError, stats, table } from "./app.js";

const scenario = byId("scenario");
let scenarioRequest;

async function renderScenario() {
  scenarioRequest?.abort();
  const current = scenarioRequest = new AbortController();
  const status = byId("scenario-status");
  status.classList.remove("error");
  status.textContent = "Menghitung skenario…";
  const button = scenario.querySelector("button");
  button.disabled = true;
  try {
    const humidity = scenario.elements.humidity.valueAsNumber;
    const rainfall = scenario.elements.rainfall.valueAsNumber;
    const grid = await request("/api/scenario", { humidity, rainfall }, current.signal);
    if (current.signal.aborted) return;
    const plotted = await chart("scenario-chart", [{
      type: "heatmap", x: grid.temperatures, y: grid.hours, z: grid.prediction, colorscale: sequential,
      colorbar: { title: { text: "sewa/jam" } },
      hovertemplate: `Jam %{y}:00<br>Suhu %{x:.2f} °C<br>RH ${humidity}% · Hujan ${rainfall} mm<br>%{z:.2f} penyewaan/jam<extra></extra>`,
    }], { xaxis: { title: { text: "Suhu (°C)" } }, yaxis: { title: { text: "Jam Seoul" }, dtick: 3 } });
    if (current.signal.aborted) return;
    plotted.removeAllListeners("plotly_click");
    plotted.on("plotly_click", ({ points }) => {
      const [{ x, y }] = points;
      location.href = `/?${new URLSearchParams({ hour: y, temperature: x, humidity, rainfall })}`;
    });
    status.textContent = grid.warnings.join(" ");
  } catch (error) {
    if (!current.signal.aborted) showError(error, status);
  } finally {
    if (scenarioRequest === current) button.disabled = false;
  }
}
scenario.addEventListener("submit", (event) => { event.preventDefault(); renderScenario(); });
renderScenario();

try {
  const data = await request("/api/evaluation");
  const segments = data.segments;
  const all = "Seluruh test";
  const labels = [all, "Jam operasional", "Jam layanan tutup", "Hujan > 0 mm", "Tanpa hujan", "Senin–Jumat", "Sabtu–Minggu", "Oktober", "November"];
  const weekday = (row) => {
    // Parse the Seoul calendar date directly to avoid a timezone shift.
    const [year, month, day] = row.timestamp.slice(0, 10).split("-").map(Number);
    return new Date(Date.UTC(year, month - 1, day)).getUTCDay();
  };
  const selectors = {
    [all]: () => true,
    "Jam operasional": (row) => row.operating,
    "Jam layanan tutup": (row) => !row.operating,
    "Hujan > 0 mm": (row) => row.rainfall > 0,
    "Tanpa hujan": (row) => row.rainfall === 0,
    "Senin–Jumat": (row) => weekday(row) >= 1 && weekday(row) <= 5,
    "Sabtu–Minggu": (row) => [0, 6].includes(weekday(row)),
    "Oktober": (row) => row.timestamp.slice(5, 7) === "10",
    "November": (row) => row.timestamp.slice(5, 7) === "11",
  };
  const segmentLabel = (label) => label === all ? "Seluruh data uji" : label;
  options(byId("segment"), labels.map((label) => [label, segmentLabel(label)]));
  table(byId("segments"), ["Segmen", "Observasi", "MAE", "RMSE", "R²"], labels.map((label) => {
    const row = segments[label];
    return [segmentLabel(label), integer(row.n), number(row.MAE), number(row.RMSE), row.R2 === null ? "Tidak tersedia" : precise(row.R2, 3)];
  }));

  function render() {
    const segment = byId("segment").value;
    const metric = segments[segment];
    stats(byId("metrics"), [
      ["Observasi", integer(metric.n)], ["MAE (sewa/jam)", number(metric.MAE)], ["RMSE (sewa/jam)", number(metric.RMSE)],
      ["R²", metric.R2 === null ? "Tidak tersedia" : metric.R2.toLocaleString("id-ID", { minimumFractionDigits: 3, maximumFractionDigits: 3 })],
    ]);
    const rows = data.predictions.filter(selectors[segment]);
    const actual = rows.map((row) => row.actual);
    const predicted = rows.map((row) => row.prediction);
    const stamps = rows.map((row) => row.timestamp.slice(0, 19));
    const tooltip = rows.map((row) => `${localTime(row.timestamp)}<br>Residual ${number(row.residual)}`);
    const kind = byId("diagnostic").value;
    const note = byId("chart-note");
    let series;
    let layout;
    if (kind === "timeline") {
      series = [
        { name: "Aktual", x: stamps, y: actual, line: { color: "#385C82" } },
        { name: "Estimasi", x: stamps, y: predicted, line: { color: "#39836D", dash: "dash" } },
      ].map((trace) => ({
        ...trace, mode: "lines", text: tooltip, hovertemplate: "%{text}<br>%{y:.2f} sewa/jam<extra>%{fullData.name}</extra>",
      }));
      layout = {
        xaxis: {
          type: "date", range: segment === all ? ["2018-10-15", "2018-10-20"] : undefined,
          rangeselector: { buttons: [{ count: 5, step: "day", label: "5 hari" }, { count: 14, step: "day", label: "14 hari" }, { step: "all", label: "Semua" }], y: 1.2 },
        }, yaxis: { title: { text: "Penyewaan/jam" } }, margin: { l: 52, r: 14, t: 60, b: 44 },
      };
      note.textContent = "Beberapa puncak aktual pada data uji melampaui estimasi.";
    } else if (kind === "scatter") {
      const max = Math.max(1, ...actual, ...predicted);
      series = [
        { name: "Ideal", x: [0, max], y: [0, max], mode: "lines", line: { color: "#899b92", dash: "dot" } },
        { name: "Observasi", x: actual, y: predicted, mode: "markers", text: tooltip, marker: { color: "#39836D", opacity: 0.55 },
          hovertemplate: "%{text}<br>Aktual %{x:.0f}<br>Estimasi %{y:.2f}<extra></extra>" },
      ];
      layout = { xaxis: { title: { text: "Aktual" } }, yaxis: { title: { text: "Estimasi" } } };
      note.textContent = "Titik di bawah garis ideal menunjukkan estimasi yang lebih rendah daripada aktual.";
    } else if (kind === "residual") {
      series = [{ type: "histogram", x: rows.map((row) => row.residual), marker: { color: "#39836D" } }];
      layout = {
        xaxis: { title: { text: "Residual (aktual − prediksi)" } }, yaxis: { title: { text: "Observasi" } },
        shapes: [{ type: "line", x0: 0, x1: 0, y0: 0, y1: 1, yref: "paper", line: { color: "#576760", dash: "dot" } }],
      };
      note.textContent = "Residual positif menunjukkan estimasi yang lebih rendah daripada aktual.";
    } else {
      const hours = Array.from({ length: 24 }, (_, hour) => {
        const selected = rows.filter((row) => row.hour === hour);
        return {
          hour, n: selected.length, MAE: selected.length
            ? selected.reduce((sum, row) => sum + Math.abs(row.residual), 0) / selected.length : null,
        };
      });
      series = [{
        type: "bar", x: hours.map((item) => item.hour), y: hours.map((item) => item.MAE),
        customdata: hours.map((item) => item.n), marker: { color: "#39836D" },
        hovertemplate: "Jam %{x}:00<br>MAE %{y:.2f}<br>n = %{customdata}<extra></extra>",
      }];
      layout = { xaxis: { title: { text: "Jam Seoul" }, dtick: 3 }, yaxis: { title: { text: "MAE" } } };
      note.textContent = segment === all ? "Pada seluruh data uji, MAE tertinggi terjadi pukul 08.00, disusul pukul 18.00." : "Jam tanpa observasi tidak memiliki nilai MAE.";
    }
    chart("evaluation-chart", series, layout);
  }
  byId("segment").addEventListener("change", render);
  byId("diagnostic").addEventListener("change", render);
  render();
} catch (error) {
  showError(error);
}
