import { bridgeFor, impliedGrowth, monteCarlo, scenarios, sensitivity, value } from "./engine.js";

const NAMES = {
  AAPL: "Apple", ABT: "Abbott", ACN: "Accenture", ADBE: "Adobe", AMZN: "Amazon", COST: "Costco",
  CRM: "Salesforce", GOOGL: "Alphabet", HD: "Home Depot", ISRG: "Intuitive Surgical", KO: "Coca-Cola",
  LOW: "Lowe's", META: "Meta", MSFT: "Microsoft", NFLX: "Netflix", NVDA: "NVIDIA", PEP: "PepsiCo",
  PG: "Procter & Gamble", SBUX: "Starbucks", TMO: "Thermo Fisher", TXN: "Texas Instruments",
  UNP: "Union Pacific", WMT: "Walmart",
};
const MAIN = [
  ["growth", "Revenue growth, first year", -0.1, 0.5],
  ["margin_end", "Operating margin, final year", 0.01, 0.75],
  ["wacc", "Discount rate (WACC)", 0.055, 0.16],
  ["terminal_growth", "Terminal growth", 0, 0.04],
];
const MORE = [
  ["ronic", "Return on new capital", 0.08, 0.5],
  ["capex_pct", "Capital spending today, share of revenue", 0, 0.5],
  ["tax", "Tax rate", 0.1, 0.35],
  ["nwc_pct", "Working capital per new revenue dollar", 0, 0.3],
];

const $ = (id) => document.getElementById(id);
const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
const usd = (x) => x.toLocaleString("en-US", { style: "currency", currency: "USD" });
const whole = (x) => Math.round(x).toLocaleString("en-US").replace("-", "−");
const billions = (x) => (x >= 999500 ? `$${(x / 1e6).toFixed(1)}T` : `$${whole(x / 1e3)}B`);
const day = (iso) => new Date(`${iso}T12:00:00`).toLocaleDateString("en-US", { year: "numeric", month: "short", day: "numeric" });
const esc = (s) => String(s).replace(/[&<>"']/g, (ch) => `&#${ch.charCodeAt(0)};`);
const possessive = (n) => (n.endsWith("'s") ? n : n.endsWith("s") ? `${n}'` : `${n}'s`);

let data;
let ticker;
let company;
let assumptions;

function buildControls() {
  const html = (list) => list.map(([key, label, min, max]) => `<div class="control">
    <label for="i-${key}">${label}<output id="o-${key}" for="i-${key}"></output></label>
    <input type="range" id="i-${key}" data-key="${key}" min="${min}" max="${max}" step="0.001"></div>`).join("");
  $("sliders").innerHTML = html(MAIN);
  $("more").innerHTML = html(MORE);
  $("controls").addEventListener("input", (event) => {
    const key = event.target.dataset.key;
    if (!key) return;
    assumptions[key] = Number(event.target.value);
    render();
  });
  $("reset").addEventListener("click", () => { assumptions = { ...company.assumptions }; syncControls(); render(); });
}

function syncControls() {
  // State keeps full precision; a slider only overwrites it when it is moved.
  for (const [key] of [...MAIN, ...MORE]) $(`i-${key}`).value = assumptions[key];
}

function select(next) {
  ticker = data.companies[next] ? next : "AAPL";
  company = data.companies[ticker];
  assumptions = { ...company.assumptions };
  $("company").value = ticker;
  syncControls();
  renderCompany();
  render();
}

function path(points) {
  return points.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join("");
}

function niceStep(max, count = 4) {
  const raw = max / count;
  const base = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 2.5, 5, 10].map((m) => m * base).find((s) => s >= raw);
}

function drawRevenue(mine, market) {
  const box = $("chart");
  const { clientWidth: W, clientHeight: H } = box;
  const start = new Date(company.period_end).getTime();
  const year = 365.25 * 864e5;
  const past = company.history.slice(-10)
    .map((h) => ({ t: (new Date(h.end) - start) / year, v: h.revenue }))
    .filter((p) => p.t < -0.05);
  past.push({ t: 0, v: company.ttm.revenue });
  const ahead = (rows) => [{ t: 0, v: company.ttm.revenue }, ...rows.map((r) => ({ t: r.year, v: r.revenue }))];
  const a = ahead(mine);
  const b = market && ahead(market);
  const top = Math.max(...[...past, ...a, ...(b || [])].map((p) => p.v)) * 1.08;
  const m = { l: 52, r: 118, t: 12, b: 28 };
  const t0 = past[0].t;
  const x = (t) => m.l + ((t - t0) / (10 - t0)) * (W - m.l - m.r);
  const y = (v) => H - m.b - (v / top) * (H - m.t - m.b);
  const xy = (list) => list.map((p) => [x(p.t), y(p.v)]);
  const step = niceStep(top);
  let grid = "";
  for (let v = 0; v <= top; v += step) {
    grid += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}" stroke="var(--rule)"/><text x="${m.l - 8}" y="${y(v) + 4}" text-anchor="end">${(v / 1e3).toLocaleString("en-US")}</text>`;
  }
  const endYear = new Date(company.period_end).getFullYear();
  const ticks = [Math.ceil(t0), 0, 5, 10].map((t) => `<text x="${x(t)}" y="${H - 8}" text-anchor="middle">${endYear + t}</text>`).join("");
  // Keep the two end labels from colliding when the paths finish close together.
  let ya = y(a[10].v);
  let yb = b ? y(b[10].v) : null;
  if (b && Math.abs(ya - yb) < 40) {
    const mid = Math.min(Math.max((ya + yb) / 2, m.t + 30), H - m.b - 30);
    const sign = ya <= yb ? -1 : 1;
    ya = mid + sign * 20;
    yb = mid - sign * 20;
  }
  const label = (yy, text, v) => `<text class="strong" x="${x(10) + 10}" y="${yy}">${text}</text><text x="${x(10) + 10}" y="${yy + 16}">${billions(v)} in ${endYear + 10}</text>`;
  box.innerHTML = `<svg role="img" aria-label="Revenue history and two forecast paths. The same figures are in the forecast table below.">
    ${grid}${ticks}
    <line x1="${x(0)}" x2="${x(0)}" y1="${m.t}" y2="${H - m.b}" stroke="var(--soft)" stroke-dasharray="3 4"/>
    ${b ? `<path d="${path(xy(b))}" fill="none" stroke="var(--price)" stroke-width="2.5"/><circle cx="${x(10)}" cy="${y(b[10].v)}" r="4.5" fill="var(--price)"/>` : ""}
    <path d="${path(xy(a))}" fill="none" stroke="var(--case)" stroke-width="2.5"/><circle cx="${x(10)}" cy="${y(a[10].v)}" r="4.5" fill="var(--case)"/>
    <path d="${path(xy(past))}" fill="none" stroke="var(--ink)" stroke-width="2.5"/>
    ${b ? label(yb, "Price needs", b[10].v) : ""}${label(ya, "Your case", a[10].v)}
    <line id="cross" y1="${m.t}" y2="${H - m.b}" stroke="var(--soft)" visibility="hidden"/></svg><div class="tip" hidden></div>`;
  const tip = box.querySelector(".tip");
  const cross = box.querySelector("#cross");
  box.onpointermove = (event) => {
    const px = event.clientX - box.getBoundingClientRect().left;
    const all = [...past, ...a.slice(1)];
    const near = all.reduce((best, p) => (Math.abs(x(p.t) - px) < Math.abs(x(best.t) - px) ? p : best));
    const i = a.findIndex((p) => p.t === near.t);
    const when = near.t === 0 ? "Trailing year" : endYear + Math.round(near.t);
    tip.innerHTML = i > 0
      ? `${when}<br>Your case ${billions(a[i].v)}${b ? `<br>Price needs ${billions(b[i].v)}` : ""}`
      : `${when}<br>Reported ${billions(near.v)}`;
    tip.hidden = false;
    const left = x(near.t) + 12;
    tip.style.left = `${left + tip.offsetWidth > W ? x(near.t) - tip.offsetWidth - 12 : left}px`;
    tip.style.top = "8px";
    cross.setAttribute("x1", x(near.t));
    cross.setAttribute("x2", x(near.t));
    cross.setAttribute("visibility", "visible");
  };
  box.onpointerleave = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); };
}

function drawHistogram(draws, price) {
  const box = $("histogram");
  const { clientWidth: W, clientHeight: H } = box;
  const at = (q) => draws[Math.floor(q * (draws.length - 1))];
  const lo = Math.max(0, Math.min(at(0.005), price * 0.95));
  const hi = Math.max(at(0.995), price * 1.05);
  const n = 36;
  const bins = Array(n).fill(0);
  for (const d of draws) {
    const i = Math.floor(((d - lo) / (hi - lo)) * n);
    if (i >= 0 && i < n) bins[i] += 1;
  }
  const top = Math.max(...bins);
  const x = (v) => ((v - lo) / (hi - lo)) * W;
  const w = W / n;
  const bars = bins.map((c, i) => {
    const h = (c / top) * (H - 58);
    return c ? `<rect x="${i * w + 1}" y="${H - 26 - h}" width="${w - 2}" height="${h}" rx="2" fill="var(--case)"><title>${usd(lo + ((hi - lo) * i) / n)} to ${usd(lo + ((hi - lo) * (i + 1)) / n)}: ${pct(c / draws.length)} of simulations</title></rect>` : "";
  }).join("");
  const side = x(price) > W / 2 ? "end" : "start";
  box.innerHTML = `<svg role="img" aria-label="Histogram of simulated values per share, with the share price marked">${bars}
    <line x1="0" x2="${W}" y1="${H - 26}" y2="${H - 26}" stroke="var(--soft)"/>
    <line x1="${x(price)}" x2="${x(price)}" y1="18" y2="${H - 26}" stroke="var(--price)" stroke-width="2.5"/>
    <text class="strong" x="${x(price) + (side === "end" ? -8 : 8)}" y="26" text-anchor="${side}">Share price ${usd(price)}</text>
    <text x="0" y="${H - 8}">${usd(lo)}</text><text x="${W}" y="${H - 8}" text-anchor="end">${usd(hi)}</text></svg>`;
}

function renderHeadline(result, implied, name) {
  const price = usd(company.price);
  const mine = pct(assumptions.growth, 0);
  if (implied === null) {
    const cheap = result.per_share > company.price;
    $("headline").textContent = cheap
      ? `${possessive(name)} price is below this case even if revenue shrinks 30% next year`
      : `No first-year growth rate up to 100% gets this case to ${possessive(name)} price`;
  } else {
    const verb = implied < 0 ? `revenue to shrink ${pct(-implied, 0)}` : `${pct(implied, 0)} revenue growth`;
    $("headline").textContent = `${possessive(name)} share price needs ${verb} next year${implied < 0 ? "" : ", then a slow fade"}`;
  }
  const same = Math.abs(assumptions.growth - company.assumptions.growth) < 1e-9;
  const capped = Math.abs(company.recent_growth - company.assumptions.growth) > 0.001;
  const basis = !same ? "" : capped
    ? `, a cap on the ${pct(company.recent_growth, 0)} pace of the last three years,`
    : ", the pace of the last three years,";
  $("subline").textContent = `That holds at the margins and discount rate set here. Your case starts at ${mine}${basis} and is worth ${usd(result.per_share)} a share. The price was ${price} on ${day(company.price_date)}.`;
}

function render() {
  const a = assumptions;
  const bridge = bridgeFor(company);
  const revenue = company.ttm.revenue;
  const result = value(revenue, a, bridge);
  const implied = impliedGrowth(revenue, a, bridge, company.price);
  for (const [key] of [...MAIN, ...MORE]) $(`o-${key}`).textContent = pct(a[key]);
  renderHeadline(result, implied, NAMES[ticker]);
  drawRevenue(result.rows, implied === null ? null : value(revenue, { ...a, growth: implied }, bridge).rows);

  const gap = result.per_share / company.price - 1;
  $("figures").innerHTML = [
    ["Value per share", usd(result.per_share)],
    ["Against the price", `${gap >= 0 ? "+" : "−"}${pct(Math.abs(gap), 0)}`],
    ["Growth the price needs", implied === null ? "Out of range" : pct(implied)],
    ["Value after year 10", pct(result.terminal_share, 0)],
    ["Exit EV / EBITDA", `${result.exit_multiple.toFixed(1)}x`],
  ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");

  const lines = [
    ["Cash flows, years 1 to 10", result.pv_forecast],
    ["Cash flows after year 10", result.pv_terminal],
    ["Enterprise value", result.enterprise_value, 1],
    ["Cash and securities", bridge.cash],
    ["Private equity stakes", bridge.investments],
    ["Debt", -bridge.debt],
    ["Noncontrolling and preferred", -bridge.minority - bridge.preferred],
    ["Equity value", result.equity_value, 1],
  ].filter(([, v]) => v !== 0);
  $("bridge").innerHTML = `<tbody>${lines.map(([k, v, total]) => `<tr${total ? ' class="total"' : ""}><th scope="row">${k}</th><td>${whole(v)}</td></tr>`).join("")}
    <tr><th scope="row">Diluted shares, millions</th><td>${whole(bridge.shares)}</td></tr>
    <tr class="total"><th scope="row">Value per share</th><td>${usd(result.per_share)}</td></tr></tbody>`;
  $("terminal").textContent = "USD millions, present values. Balance sheet figures come from the filing linked below.";

  const s = scenarios(revenue, a, bridge);
  const draws = monteCarlo(revenue, a, bridge);
  const above = draws.filter((d) => d > company.price).length / draws.length;
  $("rangeText").textContent = `The bear case gives ${usd(s.bear)} and the bull case ${usd(s.bull)}. ${pct(above, 0)} of simulations land above the share price.`;
  drawHistogram(draws, company.price);

  const waccs = [-0.01, -0.005, 0, 0.005, 0.01].map((d) => a.wacc + d);
  const growths = [-0.01, -0.005, 0, 0.005, 0.01].map((d) => a.terminal_growth + d).filter((g) => g >= 0);
  const grid = sensitivity(revenue, a, bridge, waccs, growths);
  $("grid").innerHTML = `<thead><tr><th scope="col">WACC</th>${growths.map((g) => `<th scope="col">${pct(g)} growth</th>`).join("")}</tr></thead><tbody>${grid.map((row, i) => `<tr><th scope="row">${pct(waccs[i])}</th>${row.map((v, j) => {
    if (v === null) return "<td>n/a</td>";
    const d = v / company.price - 1;
    const now = Math.abs(waccs[i] - a.wacc) < 1e-9 && Math.abs(growths[j] - a.terminal_growth) < 1e-9;
    return `<td${now ? ' class="now"' : ""} style="background:rgb(var(${d >= 0 ? "--up" : "--down"})/${(0.08 + Math.min(Math.abs(d), 0.8) * 0.4).toFixed(2)})">${usd(v)}</td>`;
  }).join("")}</tr>`).join("")}</tbody>`;

  const rows = result.rows;
  const table = [
    ["Revenue growth", (r) => pct(r.growth)], ["Revenue", (r) => whole(r.revenue)],
    ["Operating margin", (r) => pct(r.margin)], ["Operating profit", (r) => whole(r.ebit)],
    ["Tax", (r) => whole(-r.taxes)], ["Depreciation and amortization", (r) => whole(r.da)],
    ["Capital spending", (r) => whole(-r.capex)], ["Working capital", (r) => whole(-r.nwc || 0)],
    ["Free cash flow", (r) => whole(r.fcf), 1], ["Present value", (r) => whole(r.pv), 1],
  ];
  $("forecast").innerHTML = `<thead><tr><th scope="col">Year</th>${rows.map((r) => `<th scope="col">${r.year}</th>`).join("")}</tr></thead><tbody>${table.map(([k, f, total]) => `<tr${total ? ' class="total"' : ""}><th scope="row">${k}</th>${rows.map((r) => `<td>${f(r)}</td>`).join("")}</tr>`).join("")}</tbody>`;
}

function renderCompany() {
  const c = company;
  const b = bridgeFor(c);
  const adjusted = (2 / 3) * c.beta_raw + 1 / 3;
  $("waccText").textContent = `For ${NAMES[ticker]}: a ${pct(data.risk_free)} ten-year Treasury yield plus a beta of ${adjusted.toFixed(2)} times a ${pct(data.erp)} equity risk premium, blended with debt at market weights (debt is ${pct(b.debt / (b.debt + c.price * b.shares), 0)} of capital). Beta uses five years of monthly returns against the S&P 500, pulled a third of the way to 1.`;
  $("source").innerHTML = `Trailing year to ${day(c.period_end)}, from the <a href="${esc(c.source_url)}">${esc(c.source_form)} filed ${day(c.source_filed)}</a>. Free cash flow here is operating cash flow less capital spending.`;
  $("notes").innerHTML = c.notes.length ? `<h3>Data notes for ${esc(NAMES[ticker])}</h3><ul>${c.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>` : "";
  $("excel").href = `models/${ticker}.xlsx`;
  const rows = c.history.slice(-8).map((h) => [h.end.slice(0, 7), h]);
  rows.push(["Trailing", c.ttm]);
  $("history").innerHTML = `<thead><tr><th scope="col">Year to</th><th scope="col">Revenue</th><th scope="col">Operating profit</th><th scope="col">Margin</th><th scope="col">Free cash flow</th></tr></thead><tbody>${rows.map(([k, h]) => `<tr><th scope="row">${k}</th><td>${whole(h.revenue)}</td><td>${h.ebit === null ? "n/a" : whole(h.ebit)}</td><td>${h.ebit === null ? "n/a" : pct(h.ebit / h.revenue)}</td><td>${h.cfo === null || h.capex === null ? "n/a" : whole(h.cfo - h.capex)}</td></tr>`).join("")}</tbody>`;
}

function renderStatic() {
  const t = data.backtest;
  const rule = "Three-year growth, fading";
  const flat = "Last year's growth, held flat";
  const e = t.median_error;
  $("backtestText").textContent = `The default takes three-year growth and fades it. Tested on ${t.companies} companies using only what was known at the time, its median five-year miss was ${pct(e[rule]["5"], 0)}, against ${pct(e[flat]["5"], 0)} for assuming last year's growth continues. One year ahead, the rules are about equal.`;
  $("backtest").innerHTML = `<thead><tr><th scope="col">Rule</th><th scope="col">1 year</th><th scope="col">3 years</th><th scope="col">5 years</th></tr></thead><tbody>${Object.entries(e).map(([k, v]) => `<tr${k === rule ? ' class="total"' : ""}><th scope="row">${esc(k)}</th><td>${pct(v["1"])}</td><td>${pct(v["3"])}</td><td>${pct(v["5"])}</td></tr>`).join("")}<tr><th scope="row">Forecasts tested</th><td>${t.tests["1"]}</td><td>${t.tests["3"]}</td><td>${t.tests["5"]}</td></tr></tbody>`;
  $("updated").textContent = `Data refreshed ${day(data.generated.slice(0, 10))}. Financials from SEC EDGAR; prices, Treasury yield and betas from Yahoo Finance.`;
  $("company").innerHTML = Object.keys(data.companies).sort((a, b) => NAMES[a].localeCompare(NAMES[b])).map((k) => `<option value="${k}">${esc(NAMES[k])} (${k})</option>`).join("");
}

async function start() {
  try {
    const response = await fetch("data.json");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    data = await response.json();
  } catch (error) {
    $("headline").textContent = "Company data did not load";
    $("subline").textContent = `Reload the page to try again. (${error.message})`;
    return;
  }
  buildControls();
  renderStatic();
  const fromHash = () => location.hash.slice(1).toUpperCase();
  $("company").addEventListener("change", (event) => { history.replaceState(null, "", `#${event.target.value}`); select(event.target.value); });
  addEventListener("hashchange", () => { if (data.companies[fromHash()]) select(fromHash()); });
  select(fromHash());
  let width = innerWidth;
  addEventListener("resize", () => { if (innerWidth !== width) { width = innerWidth; render(); } });
}

start();
