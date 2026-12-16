// Browser mirror of src/equity_valuation/dcf.py. Keep the two in step:
// tests/test_parity.py runs both on every company and compares the results.

export const MIN_SPREAD = 0.01;

export function terminalCapexPct(a) {
  const g = a.terminal_growth;
  return a.da_pct + (a.margin_end * (1 - a.tax) * g) / a.ronic - (a.nwc_pct * g) / (1 + g);
}

export function project(revenue, a) {
  const endCapex = terminalCapexPct(a);
  const rows = [];
  let previous = revenue;
  for (let t = 1; t <= a.years; t++) {
    const fade = a.years > 1 ? (t - 1) / (a.years - 1) : 1;
    const step = t / a.years;
    const growth = a.growth + (a.terminal_growth - a.growth) * fade;
    const sales = previous * (1 + growth);
    const margin = a.margin_start + (a.margin_end - a.margin_start) * step;
    const ebit = sales * margin;
    const taxes = Math.max(ebit, 0) * a.tax;
    const da = sales * a.da_pct;
    const capex = sales * (a.capex_pct + (endCapex - a.capex_pct) * step);
    const nwc = (sales - previous) * a.nwc_pct;
    const discount = 1 / (1 + a.wacc) ** (t - 0.5);
    const fcf = ebit - taxes + da - capex - nwc;
    rows.push({ year: t, growth, revenue: sales, margin, ebit, taxes, da, capex, nwc, fcf, discount, pv: fcf * discount });
    previous = sales;
  }
  return rows;
}

export function value(revenue, a, b) {
  if (a.years < 1) throw new RangeError("The forecast needs at least one year");
  if (a.wacc - a.terminal_growth < MIN_SPREAD - 1e-12) {
    throw new RangeError("WACC must exceed terminal growth by at least 1 point");
  }
  if (a.ronic <= 0 || b.shares <= 0) throw new RangeError("RONIC and share count must be positive");
  const rows = project(revenue, a);
  const last = rows[rows.length - 1];
  const nopat = last.ebit - last.taxes;
  const terminalFcf = nopat * (1 + a.terminal_growth) * (1 - a.terminal_growth / a.ronic);
  const terminal = terminalFcf / (a.wacc - a.terminal_growth);
  const pvTerminal = terminal * last.discount;
  const pvForecast = rows.reduce((sum, r) => sum + r.pv, 0);
  const ev = pvForecast + pvTerminal;
  const equity = ev + b.cash + b.investments - b.debt - b.minority - b.preferred;
  return {
    rows,
    pv_forecast: pvForecast,
    terminal_value: terminal,
    pv_terminal: pvTerminal,
    terminal_share: ev ? pvTerminal / ev : null,
    exit_multiple: last.ebit + last.da ? terminal / (last.ebit + last.da) : null,
    enterprise_value: ev,
    equity_value: equity,
    per_share: equity / b.shares,
  };
}

export function sensitivity(revenue, a, b, waccs, growths) {
  return waccs.map((wacc) => growths.map((g) => {
    try {
      return value(revenue, { ...a, wacc, terminal_growth: g }, b).per_share;
    } catch {
      return null;
    }
  }));
}

export function scenarios(revenue, a, b, growthShift = 0.03, marginShift = 0.1, waccShift = 0.005) {
  const run = (sign) => value(revenue, {
    ...a,
    growth: a.growth + sign * growthShift,
    margin_end: a.margin_end * (1 + sign * marginShift),
    wacc: Math.max(a.wacc - sign * waccShift, a.terminal_growth + MIN_SPREAD),
  }, b).per_share;
  return { bear: run(-1), base: run(0), bull: run(1) };
}

export function impliedGrowth(revenue, a, b, price, low = -0.3, high = 1) {
  const gap = (growth) => value(revenue, { ...a, growth }, b).per_share - price;
  if (gap(low) > 0 || gap(high) < 0) return null;
  for (let i = 0; i < 60; i++) {
    const mid = (low + high) / 2;
    if (gap(mid) < 0) low = mid;
    else high = mid;
  }
  return (low + high) / 2;
}

function mulberry32(seed) {
  let state = seed | 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function monteCarlo(revenue, a, b, draws = 2000, seed = 7, sd = {}) {
  const { growth = 0.03, margin = 0.1, wacc = 0.0075, terminal = 0.004 } = sd;
  const rand = mulberry32(seed);
  const normal = () => {
    const u = 1 - rand();
    const v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  const out = [];
  for (let i = 0; i < draws; i++) {
    const g = a.growth + growth * normal();
    const m = a.margin_end * (1 + margin * normal());
    const w = a.wacc + wacc * normal();
    const raw = a.terminal_growth + terminal * normal();
    const tg = Math.min(Math.max(raw, 0), w - 0.025);
    out.push(value(revenue, { ...a, growth: g, margin_end: m, wacc: w, terminal_growth: tg }, b).per_share);
  }
  return out.sort((x, y) => x - y);
}

export function bridgeFor(c) {
  const b = c.balance;
  return {
    cash: b.cash + b.short_investments + b.long_investments,
    investments: b.equity_stakes,
    debt: b.debt_noncurrent + b.debt_current + b.short_borrowings,
    minority: Math.max(b.minority, 0),
    preferred: b.preferred,
    shares: c.diluted_shares,
  };
}
