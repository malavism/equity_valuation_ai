"""Combine filings and market data into one valuation-ready record per company."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

from . import capital, forecast, market
from .dcf import Assumptions, Bridge, implied_growth, scenarios, value
from .edgar import DataError, load_company

UNIVERSE = {
    "AAPL": 320193, "ABT": 1800, "ACN": 1467373, "ADBE": 796343, "AMZN": 1018724,
    "COST": 909832, "CRM": 1108524, "GOOGL": 1652044, "HD": 354950, "ISRG": 1035267,
    "KO": 21344, "LOW": 60667, "META": 1326801, "MSFT": 789019, "NFLX": 1065280,
    "NVDA": 1045810, "PEP": 77476, "PG": 80424, "SBUX": 829224, "TMO": 97745,
    "TXN": 97476, "UNP": 100885, "WMT": 104169,
}


def clamp(x: float, low: float, high: float) -> float:
    return min(max(x, low), high)


def bridge_for(c: dict) -> Bridge:
    b = c["balance"]
    return Bridge(
        cash=b["cash"] + b["short_investments"] + b["long_investments"],
        investments=b["equity_stakes"],
        debt=b["debt_noncurrent"] + b["debt_current"] + b["short_borrowings"],
        minority=max(b["minority"], 0.0),
        preferred=b["preferred"],
        shares=c["diluted_shares"],
    )


def recent_growth(c: dict) -> float:
    """Annualised growth from the year end nearest three years ago to the trailing year."""
    end = date.fromisoformat(c["period_end"])
    past = [h for h in c["history"] if h["revenue"] and h["end"] < c["period_end"]]
    gap = {h["end"]: (end - date.fromisoformat(h["end"])).days / 365.25 for h in past}
    start = min(past, key=lambda h: abs(gap[h["end"]] - 3), default=None)
    if start is None or not 2.4 <= gap[start["end"]] <= 3.6:
        raise DataError("Fewer than three years of revenue")
    return (c["ttm"]["revenue"] / start["revenue"]) ** (1 / gap[start["end"]]) - 1


def default_assumptions(c: dict, risk_free: float) -> Assumptions:
    """Starting point derived from the filings. Every value is editable in the app."""
    t, b = c["ttm"], c["balance"]
    revenue = t["revenue"]
    growth = recent_growth(c)
    tax = t["tax"] / t["pretax"] if t["tax"] and t["pretax"] and t["pretax"] > 0 else 0.21
    tax = clamp(tax, 0.15, 0.27)
    operating_capital = (
        b["current_assets"] - b["cash"] - b["short_investments"]
        - (b["current_liabilities"] - b["debt_current"] - b["short_borrowings"])
    )
    bridge = bridge_for(c)
    rate = capital.wacc(
        risk_free, capital.blume(c["beta_raw"]), capital.EQUITY_RISK_PREMIUM,
        risk_free + capital.CREDIT_SPREAD, tax, c["price"] * bridge.shares, bridge.debt,
    )
    margin = t["ebit"] / revenue
    return Assumptions(
        growth=round(clamp(growth, -0.05, 0.30), 4),
        terminal_growth=forecast.TERMINAL,
        margin_start=round(margin, 4),
        margin_end=round(margin, 4),
        tax=round(tax, 4),
        da_pct=round(t["da"] / revenue, 4),
        capex_pct=round(t["capex"] / revenue, 4),
        nwc_pct=round(clamp(operating_capital / revenue, 0.0, 0.20), 4),
        ronic=0.20,
        wacc=round(rate, 4),
    )


def build_company(ticker: str, cik: int, sp500: dict, risk_free: float, cache=None) -> dict:
    c = load_company(cik, cache)
    c["ticker"] = ticker
    quote = market.last_price(ticker)
    c["price"], c["price_date"] = round(quote["price"], 2), quote["date"]
    c["beta_raw"] = round(market.beta(ticker, sp500), 3)
    c["recent_growth"] = round(recent_growth(c), 4)
    c["assumptions"] = default_assumptions(c, risk_free).to_dict()
    return c


def summary(c: dict) -> dict:
    a, bridge = Assumptions(**c["assumptions"]), bridge_for(c)
    revenue = c["ttm"]["revenue"]
    result = value(revenue, a, bridge)
    return {
        "per_share": result["per_share"],
        "upside": result["per_share"] / c["price"] - 1,
        "terminal_share": result["terminal_share"],
        "implied_growth": implied_growth(revenue, a, bridge, c["price"]),
        **scenarios(revenue, a, bridge),
    }


def build(out: Path, tickers=None, cache: Path | None = None) -> dict:
    risk_free = market.risk_free_rate()
    sp500 = market.monthly_returns("^GSPC")
    companies, failures = {}, {}
    for ticker in tickers or UNIVERSE:
        try:
            companies[ticker] = build_company(ticker, UNIVERSE[ticker], sp500, risk_free, cache)
        except (DataError, OSError, KeyError, ValueError) as error:
            failures[ticker] = f"{type(error).__name__}: {error}"
    if failures:
        # Never publish a partial refresh over a complete one.
        raise RuntimeError(f"Refresh failed for {failures}")
    data = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "risk_free": round(risk_free, 5),
        "erp": capital.EQUITY_RISK_PREMIUM,
        "credit_spread": capital.CREDIT_SPREAD,
        "backtest": forecast.backtest(
            {t: [h["revenue"] for h in c["history"]] for t, c in companies.items()}
        ),
        "companies": companies,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    return data
