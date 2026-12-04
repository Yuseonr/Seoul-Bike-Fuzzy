export const byId = (id) => document.getElementById(id);
const decimal = new Intl.NumberFormat("id-ID", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const count = new Intl.NumberFormat("id-ID");
export const number = (value) => value === null ? "Tidak tersedia" : decimal.format(value);
export const integer = (value) => count.format(value);
export const precise = (value, digits = 5) => {
  if (value !== 0 && Math.abs(value) < 0.001) return value.toExponential(3);
  return value.toLocaleString("id-ID", { maximumFractionDigits: digits });
};
const displayFeatures = {
  jam_sin: "Sinus jam", jam_cos: "Kosinus jam", suhu: "Suhu",
  kelembapan: "Kelembapan", hujan_log: "ln(1 + hujan)",
};
export const featureLabel = (key) => displayFeatures[key] ?? key;
export const subsets = { train: "Latih", validation: "Validasi", test: "Uji" };
export const inputFields = ["hour", "temperature", "humidity", "rainfall", "operating"];
export const hourLabel = (hour) => `${String(hour).padStart(2, "0")}.00`;
export const localTime = (stamp) => stamp.slice(0, 16).replace("T", " · ");

export async function request(url, body, signal) {
  const options = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
  const response = await fetch(url, { ...options, signal });
  const data = await response.json();
  if (!response.ok) {
    const fields = Object.values(data.error?.fields || {}).join(" ");
    throw new Error([data.error?.message || "Request gagal.", fields].filter(Boolean).join(" "));
  }
  return data;
}

export function options(select, entries) {
  select.replaceChildren(...entries.map(([value, label]) => new Option(label, value)));
}

export function stats(node, pairs) {
  node.replaceChildren(...pairs.map(([label, value]) => {
    const item = document.createElement("div");
    item.className = "stat";
    const title = document.createElement("span");
    title.textContent = label;
    const content = document.createElement("strong");
    content.textContent = value;
    item.append(title, content);
    return item;
  }));
}

export function table(node, fields, rows) {
  const wrapper = document.createElement("div");
  wrapper.className = "table-scroll";
  wrapper.tabIndex = 0;
  const element = document.createElement("table");
  const head = element.createTHead().insertRow();
  for (const field of fields) {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = field;
    head.append(cell);
  }
  const body = element.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    for (const value of row) {
      const cell = tr.insertCell();
      if (value instanceof Node) cell.append(value);
      else cell.textContent = value;
    }
  }
  wrapper.append(element);
  node.replaceChildren(wrapper);
}

export function formula(id, tex) {
  window.katex.render(tex, byId(id), { displayMode: true, trust: false, throwOnError: false });
}

export function showError(error, target = byId("error")) {
  target.textContent = error.message || "Terjadi kesalahan saat memuat data.";
  target.hidden = false;
  target.classList.add("error");
}

export const colors = ["#4975A8", "#B47B35", "#39836D", "#A46383", "#7865A7"];
export const dashes = ["solid", "dash", "dot", "dashdot", "longdash"];
export const sequential = [[0, "#edf2ef"], [0.35, "#9dc5b7"], [0.7, "#4c8c7a"], [1, "#194c40"]];
const observers = new WeakMap();

export function chart(id, data, custom = {}) {
  const node = byId(id);
  const baseAxis = { gridcolor: "#E4EAE6", zerolinecolor: "#b6c8bf", automargin: true };
  const { xaxis, yaxis, ...layout } = custom;
  const plotted = window.Plotly.react(node, data, {
    autosize: true, margin: { l: 44, r: 14, t: 14, b: 45 },
    font: { family: "system-ui, sans-serif", size: 12, color: "#35463e" },
    paper_bgcolor: "#fff", plot_bgcolor: "#fff",
    legend: { orientation: "h", y: 1.12 },
    ...layout, xaxis: { ...baseAxis, ...xaxis }, yaxis: { ...baseAxis, ...yaxis },
  }, { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d"] });
  if (!observers.has(node)) {
    let width = 0;
    const observer = new ResizeObserver(([entry]) => {
      const next = entry.contentRect.width;
      if (next > 0 && next !== width && node._fullLayout) window.Plotly.Plots.resize(node);
      width = next;
    });
    observer.observe(node);
    observers.set(node, observer);
  }
  return plotted;
}
