import { byId, chart, colors, featureLabel, integer, localTime, options, precise, request, showError, stats, table } from "./app.js";

try {
  const [data, model] = await Promise.all([request("/api/clusters"), request("/api/model")]);
  const { FPC, XB, iterations, converged } = data.diagnostics;
  const names = model.rule_names;
  stats(byId("cluster-stats"), [
    ["Kelompok", names.length], ["Observasi pembentuk aturan", integer(data.count)],
    ["Iterasi", iterations], ["FPC", precise(FPC, 4)], ["Xie–Beni", precise(XB, 4)],
  ]);
  options(byId("cluster-filter"), [["", "Semua cluster"], ...names.map((name) => [name, name])]);

  function showPoint(point) {
    table(byId("point"), ["Observasi Seoul", "Suhu (°C)", "RH (%)", "Hujan (mm)", ...names], [[
      localTime(point.timestamp), point.temperature, point.humidity, point.rainfall, ...point.membership.map((v) => precise(v)),
    ]]);
  }

  async function plotPca() {
    const active = byId("cluster-filter").value;
    const traces = names.flatMap((name, i) => {
      if (active && name !== active) return [];
      const points = data.points.filter((point) => point.rule === name);
      const hover = points.map((p) => [
        localTime(p.timestamp), `Suhu ${p.temperature} °C · RH ${p.humidity}% · Hujan ${p.rainfall} mm`,
        names.map((id, j) => `${id} ${precise(p.membership[j])}`).join(" · "),
      ].join("<br>"));
      return [{
        name, x: points.map((p) => p.x), y: points.map((p) => p.y), mode: "markers",
        marker: { color: colors[i], size: 7, opacity: 0.55 },
        text: hover, customdata: points, hovertemplate: "%{text}<extra>%{fullData.name}</extra>",
      }, {
        name: `Centroid ${name}`, x: [data.centers[i][0]], y: [data.centers[i][1]], mode: "markers",
        marker: { color: colors[i], symbol: "x", size: 14, line: { color: "#263c32", width: 1 } },
        hovertemplate: "PC1 %{x:.3f}<br>PC2 %{y:.3f}<extra>%{fullData.name}</extra>", showlegend: false,
      }];
    });
    const labels = data.explained_variance_ratio.map((v, i) => `PC${i + 1} · ${precise(100 * v, 1)}%`);
    await chart("pca", traces, { xaxis: { title: { text: labels[0] } }, yaxis: { title: { text: labels[1] } } });
  }

  await plotPca();
  byId("pca").on("plotly_click", ({ points }) => {
    if (points[0].customdata) showPoint(points[0].customdata);
  });
  byId("cluster-filter").addEventListener("change", () => {
    showPoint(data.points.find((point) => !byId("cluster-filter").value || point.rule === byId("cluster-filter").value));
    plotPca().catch(showError);
  });
  showPoint(data.points[0]);

  chart("history", [{
    x: data.history.map((_, i) => i + 1), y: data.history, mode: "lines", line: { color: colors[2] },
    hovertemplate: "Iterasi %{x}<br>Jm %{y:.5f}<extra></extra>",
  }], { xaxis: { title: { text: "Iterasi" } }, yaxis: { title: { text: "Fungsi objektif Jm" } } });
  byId("convergence").textContent = `${converged ? "Konvergen" : "Batas iterasi tercapai"} · toleransi ${model.config.tol.toExponential()}`;
  chart("centroids", [{
    type: "heatmap", x: model.feature_names.map(featureLabel), y: names, z: model.centers, zmid: 0, colorscale: "RdBu",
    hovertemplate: "%{y} · %{x}<br>z %{z:.4f}<extra></extra>",
  }], { yaxis: { autorange: "reversed" } });
  table(byId("group-table"), ["Aturan", "Observasi dominan", "Porsi", "Rata-rata keanggotaan"],
    data.groups.map((group) => [group.rule, integer(group.dominant_count),
      `${precise(100 * group.dominant_count / data.count, 1)}%`, precise(group.mean_membership, 4)]));
  table(byId("center-table"), ["Aturan", ...model.feature_names.map(featureLabel)],
    model.feature_centers.map((row, i) => [names[i], ...row.map((v) => precise(v, 4))]));
} catch (error) {
  showError(error);
}
