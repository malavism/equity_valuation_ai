"""Unlevered free cash flow DCF. Pure functions, no I/O, USD millions.

web/engine.js mirrors this file so the site can recalculate in the browser.
tests/test_parity.py fails if the two ever disagree.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

MIN_SPREAD = 0.01  # WACC must exceed terminal growth by at least this much


@dataclass(frozen=True)
class Assumptions:
    growth: float  # revenue growth in year 1
    terminal_growth: float
    margin_start: float  # trailing operating margin
    margin_end: float  # operating margin in the final year
    tax: float
    da_pct: float  # depreciation and amortisation / revenue
    capex_pct: float  # trailing capex / revenue
    nwc_pct: float  # working capital needed per dollar of new revenue
    ronic: float  # return on new invested capital in perpetuity
    wacc: float
    years: int = 10

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Bridge:
    """Claims between enterprise value and common equity."""

    cash: float
    investments: float
    debt: float
    minority: float
    preferred: float
    shares: float

    def equity_value(self, enterprise_value: float) -> float:
        return (
            enterprise_value + self.cash + self.investments
            - self.debt - self.minority - self.preferred
        )


def terminal_capex_pct(a: Assumptions) -> float:
    """Capex that makes final-year reinvestment equal growth / RONIC.

    This ties terminal growth to the investment needed to fund it. Without it,
    raising terminal growth looks free and inflates the value.
    """
    g = a.terminal_growth
    nopat_margin = a.margin_end * (1 - a.tax)
    return a.da_pct + nopat_margin * g / a.ronic - a.nwc_pct * g / (1 + g)


def project(revenue: float, a: Assumptions) -> list[dict]:
    """Growth fades in a straight line to the terminal rate; so do margin and capex."""
    end_capex = terminal_capex_pct(a)
    rows, previous = [], revenue
    for t in range(1, a.years + 1):
        fade = (t - 1) / (a.years - 1) if a.years > 1 else 1.0
        step = t / a.years
        growth = a.growth + (a.terminal_growth - a.growth) * fade
        sales = previous * (1 + growth)
        margin = a.margin_start + (a.margin_end - a.margin_start) * step
        ebit = sales * margin
        taxes = max(ebit, 0.0) * a.tax
        da = sales * a.da_pct
        capex = sales * (a.capex_pct + (end_capex - a.capex_pct) * step)
        nwc = (sales - previous) * a.nwc_pct
        discount = 1 / (1 + a.wacc) ** (t - 0.5)  # cash arrives through the year
        fcf = ebit - taxes + da - capex - nwc
        rows.append({
            "year": t, "growth": growth, "revenue": sales, "margin": margin, "ebit": ebit,
            "taxes": taxes, "da": da, "capex": capex, "nwc": nwc, "fcf": fcf,
            "discount": discount, "pv": fcf * discount,
        })
        previous = sales
    return rows


def value(revenue: float, a: Assumptions, bridge: Bridge) -> dict:
    if a.years < 1:
        raise ValueError("The forecast needs at least one year")
    if a.wacc - a.terminal_growth < MIN_SPREAD - 1e-12:
        raise ValueError("WACC must exceed terminal growth by at least 1 point")
    if a.ronic <= 0 or bridge.shares <= 0:
        raise ValueError("RONIC and share count must be positive")
    rows = project(revenue, a)
    last = rows[-1]
    # Next-year NOPAT less the reinvestment that growth requires.
    nopat = last["ebit"] - last["taxes"]
    terminal_fcf = nopat * (1 + a.terminal_growth) * (1 - a.terminal_growth / a.ronic)
    terminal = terminal_fcf / (a.wacc - a.terminal_growth)
    pv_terminal = terminal * last["discount"]  # same mid-year timing as the flows
    pv_forecast = sum(r["pv"] for r in rows)
    ev = pv_forecast + pv_terminal
    equity = bridge.equity_value(ev)
    return {
        "rows": rows,
        "pv_forecast": pv_forecast,
        "terminal_value": terminal,
        "pv_terminal": pv_terminal,
        "terminal_share": pv_terminal / ev if ev else None,
        "exit_multiple": terminal / (last["ebit"] + last["da"]) if last["ebit"] + last["da"] else None,
        "enterprise_value": ev,
        "equity_value": equity,
        "per_share": equity / bridge.shares,
    }


def sensitivity(revenue, a, bridge, waccs, growths) -> list[list[float | None]]:
    """Value per share over a WACC x terminal growth grid; None where undefined."""
    grid = []
    for w in waccs:
        row = []
        for g in growths:
            try:
                case = replace(a, wacc=w, terminal_growth=g)
                row.append(value(revenue, case, bridge)["per_share"])
            except ValueError:
                row.append(None)
        grid.append(row)
    return grid


def scenarios(revenue, a, bridge, growth_shift=0.03, margin_shift=0.10, wacc_shift=0.005) -> dict:
    """Bear and bull move three inputs together.

    Growth shifts by 3 points, the final margin by a tenth of itself (so a 4%
    grocer and a 45% software margin are stressed alike), and WACC by half a point.
    """
    out = {}
    for name, sign in (("bear", -1), ("base", 0), ("bull", 1)):
        case = replace(
            a,
            growth=a.growth + sign * growth_shift,
            margin_end=a.margin_end * (1 + sign * margin_shift),
            wacc=max(a.wacc - sign * wacc_shift, a.terminal_growth + MIN_SPREAD),
        )
        out[name] = value(revenue, case, bridge)["per_share"]
    return out


def implied_growth(revenue, a, bridge, price, low=-0.30, high=1.0) -> float | None:
    """Year-1 growth at which the model equals the market price (reverse DCF)."""
    def gap(g):
        return value(revenue, replace(a, growth=g), bridge)["per_share"] - price

    if gap(low) > 0 or gap(high) < 0:
        return None
    for _ in range(60):
        mid = (low + high) / 2
        if gap(mid) < 0:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def _mulberry32(seed: int):
    """Small seeded generator that gives identical streams in Python and JavaScript."""
    state = seed & 0xFFFFFFFF

    def imul(x, y):
        return (x * y) & 0xFFFFFFFF

    def draw() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = imul(state ^ (state >> 15), 1 | state)
        t = ((t + imul(t ^ (t >> 7), 61 | t)) & 0xFFFFFFFF) ^ t
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    return draw


def monte_carlo(revenue, a, bridge, draws=2000, seed=7,
                sd_growth=0.03, sd_margin=0.10, sd_wacc=0.0075, sd_terminal=0.004) -> list[float]:
    """Sorted per-share values under independent normal shocks to four inputs.

    The spread describes uncertainty in these inputs only. It is not a forecast
    of the share price.
    """
    from math import cos, log, pi, sqrt

    rand = _mulberry32(seed)

    def normal():
        u, v = 1 - rand(), rand()
        return sqrt(-2 * log(u)) * cos(2 * pi * v)

    out = []
    for _ in range(draws):
        growth = a.growth + sd_growth * normal()
        margin = a.margin_end * (1 + sd_margin * normal())
        wacc = a.wacc + sd_wacc * normal()
        terminal = a.terminal_growth + sd_terminal * normal()
        terminal = min(max(terminal, 0.0), wacc - 0.025)  # keep a sensible spread
        case = replace(a, growth=growth, margin_end=margin, wacc=wacc, terminal_growth=terminal)
        out.append(value(revenue, case, bridge)["per_share"])
    return sorted(out)
