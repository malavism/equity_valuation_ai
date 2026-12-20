"""Turn SEC EDGAR XBRL company facts into a clean financial history.

Only the official JSON API at data.sec.gov is used. Every figure keeps the
accession number of the filing it came from, so it can be traced back.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from datetime import date
from pathlib import Path

BASE = "https://data.sec.gov"
MILLION = 1e6

# Companies label the same line differently, so each item has an ordered
# list of US-GAAP tags. Earlier tags win when several cover the same period.
FLOW_TAGS = {
    "revenue": [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
    ],
    "ebit": ["OperatingIncomeLoss"],
    "pretax": [
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesDomestic",
    ],
    "tax": ["IncomeTaxExpenseBenefit"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "da": [
        "DepreciationDepletionAndAmortization",
        "DepreciationAmortizationAndAccretionNet",
        "DepreciationAndAmortization",
        "DepreciationAmortizationAndOther",
    ],
    # Used together when a company reports no combined figure.
    "depreciation": ["Depreciation"],
    "amortisation": ["AmortizationOfIntangibleAssets"],
    "cfo": [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ],
    "capex": [
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
        "PaymentsToAcquireOtherPropertyPlantAndEquipment",
    ],
    "sbc": ["ShareBasedCompensation"],
}

STOCK_TAGS = {
    "cash": [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ],
    "short_investments": [
        "MarketableSecuritiesCurrent",
        "ShortTermInvestments",
        "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
        "DebtSecuritiesAvailableForSaleExcludingAccruedInterestCurrent",
        "DebtSecuritiesCurrent",
    ],
    "long_investments": [
        "MarketableSecuritiesNoncurrent",
        "AvailableForSaleSecuritiesDebtSecuritiesNoncurrent",
        "DebtSecuritiesAvailableForSaleExcludingAccruedInterestNoncurrent",
    ],
    "equity_stakes": ["EquitySecuritiesWithoutReadilyDeterminableFairValueAmount"],
    "debt_noncurrent": [
        "LongTermDebtNoncurrent",
        "LongTermDebtAndCapitalLeaseObligations",
        "LongTermDebt",
    ],
    "debt_current": [
        "DebtCurrent",
        "LongTermDebtCurrent",
        "LongTermDebtAndCapitalLeaseObligationsCurrent",
    ],
    "short_borrowings": ["CommercialPaper", "ShortTermBorrowings"],
    "minority": ["MinorityInterest"],
    "preferred": ["PreferredStockValue"],
    "current_assets": ["AssetsCurrent"],
    "current_liabilities": ["LiabilitiesCurrent"],
}


class DataError(ValueError):
    """The filing data cannot support a valuation."""


def _days(a: str, b: str) -> int:
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


def user_agent() -> str:
    """The SEC asks automated clients to identify themselves: "Name email".

    A secret pasted with a line break (name and email on separate lines, or a
    trailing newline) is not a valid HTTP header, so whitespace is collapsed.
    """
    agent = " ".join(os.getenv("SEC_USER_AGENT", "").split())
    return agent or "equity-valuation-demo"


def fetch_json(path: str, cache_dir: Path | None = None, max_age_hours: float = 12) -> dict:
    """GET a data.sec.gov document, with an optional on-disk cache."""
    cache = cache_dir / path.strip("/").replace("/", "_") if cache_dir else None
    if cache and cache.exists() and time.time() - cache.stat().st_mtime < max_age_hours * 3600:
        return json.loads(cache.read_text())
    request = urllib.request.Request(BASE + path, headers={"User-Agent": user_agent()})
    with urllib.request.urlopen(request, timeout=60) as response:
        body = response.read()
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(body)
    time.sleep(0.15)  # stay well inside the SEC's 10 requests per second
    return json.loads(body)


def _facts(gaap: dict, tag: str, unit: str = "USD") -> list[dict]:
    rows = gaap.get(tag, {}).get("units", {}).get(unit, [])
    rows = [r for r in rows if r.get("form", "").startswith(("10-K", "10-Q"))]
    return sorted(rows, key=lambda r: r["filed"])  # later filings overwrite earlier


def annual_flows(gaap: dict, tags: list[str]) -> dict[str, dict]:
    """Full-year values keyed by fiscal year end, using the latest restatement."""
    out: dict[str, dict] = {}
    for tag in reversed(tags):
        for r in _facts(gaap, tag):
            if "start" in r and 350 <= _days(r["start"], r["end"]) <= 380:
                out[r["end"]] = {"val": r["val"], "accn": r["accn"], "tag": tag}
    return dict(sorted(out.items()))


def trailing_flow(gaap: dict, tags: list[str], end: str) -> float | None:
    """Trailing twelve months to ``end``: last year + this YTD - prior YTD."""
    for tag in tags:
        rows = [r for r in _facts(gaap, tag) if "start" in r]
        full = [r for r in rows if r["end"] == end and 350 <= _days(r["start"], end) <= 380]
        if full:
            return full[-1]["val"]
        ytd = [r for r in rows if r["end"] == end and _days(r["start"], end) < 350]
        if not ytd:
            continue
        this = max(ytd, key=lambda r: (_days(r["start"], r["end"]), r["filed"]))
        length = _days(this["start"], end)
        prior = [
            r for r in rows
            if 355 <= _days(r["end"], end) <= 375
            and abs(_days(r["start"], r["end"]) - length) <= 10
        ]
        year = [
            r for r in rows
            if 350 <= _days(r["start"], r["end"]) <= 380
            and abs(_days(r["end"], this["start"]) - 1) <= 3
        ]
        if prior and year:
            return year[-1]["val"] + this["val"] - prior[-1]["val"]
    return None


def stock_at(gaap: dict, tags: list[str], end: str) -> float | None:
    for tag in tags:
        rows = [r for r in _facts(gaap, tag) if r["end"] == end and "start" not in r]
        if rows:
            return rows[-1]["val"]
    return None


def _latest_period(gaap: dict) -> dict:
    rows = [r for t in FLOW_TAGS["revenue"] for r in _facts(gaap, t)]
    if not rows:
        raise DataError("No US-GAAP revenue found")
    return max(rows, key=lambda r: (r["end"], r["filed"]))


def _combine_da(row: dict) -> None:
    """Fall back to depreciation plus intangible amortisation, then drop the parts."""
    depreciation, amortisation = row.pop("depreciation"), row.pop("amortisation")
    if row["da"] is None and depreciation is not None:
        row["da"] = round(depreciation + (amortisation or 0.0), 1)


def normalise(facts: dict, submissions: dict) -> dict:
    """Build the history, trailing-year base and balance sheet in USD millions."""
    sic = int(submissions.get("sic") or 0)
    if 6000 <= sic <= 6799:
        raise DataError(
            "Banks, insurers and REITs need a dividend or excess-return model, "
            "not an operating-cash-flow DCF"
        )
    gaap = facts["facts"].get("us-gaap", {})
    latest = _latest_period(gaap)
    end = latest["end"]

    annual = {k: annual_flows(gaap, tags) for k, tags in FLOW_TAGS.items()}
    history = []
    for year_end, fact in annual["revenue"].items():
        row = {"end": year_end, "accn": fact["accn"]}
        for key, series in annual.items():
            row[key] = round(series[year_end]["val"] / MILLION, 1) if year_end in series else None
        _combine_da(row)
        history.append(row)

    ttm = {}
    for key, tags in FLOW_TAGS.items():
        value = trailing_flow(gaap, tags, end)
        ttm[key] = round(value / MILLION, 1) if value is not None else None
    _combine_da(ttm)
    notes = []
    if ttm["da"] is None:
        # Some companies tag depreciation only once a year.
        full = [h for h in history if h["da"] and h["revenue"]]
        if full:
            ttm["da"] = round(full[-1]["da"] / full[-1]["revenue"] * ttm["revenue"], 1)
            notes.append(
                "Depreciation is tagged only in the annual report, so the trailing "
                "figure uses the last full year's share of revenue."
            )
    missing = [k for k in ("revenue", "ebit", "da", "capex") if ttm[k] is None]
    if missing:
        raise DataError(f"Missing trailing-year figures: {', '.join(missing)}")

    balance = {}
    for key, tags in STOCK_TAGS.items():
        value = stock_at(gaap, tags, end)
        balance[key] = round(value / MILLION, 1) if value is not None else 0.0
    # LongTermDebt already includes the current portion; do not count it twice.
    if stock_at(gaap, STOCK_TAGS["debt_noncurrent"][:2], end) is None and balance["debt_noncurrent"]:
        balance["debt_current"] = 0.0
    # DebtCurrent already includes commercial paper and short-term borrowings.
    if stock_at(gaap, ["DebtCurrent"], end) is not None:
        balance["short_borrowings"] = 0.0

    if not any(balance[k] for k in ("debt_noncurrent", "debt_current", "short_borrowings")):
        notes.append("No borrowings are tagged in the latest filing. Check the balance sheet.")
    if balance["equity_stakes"]:
        notes.append("Private equity stakes are included at the carrying value in the filing.")

    shares = [
        r for r in _facts(gaap, "WeightedAverageNumberOfDilutedSharesOutstanding", "shares")
        if "start" in r
    ]
    if not shares:
        raise DataError("No diluted share count found")
    newest = max(r["end"] for r in shares)
    latest_shares = min(
        (r for r in shares if r["end"] == newest), key=lambda r: _days(r["start"], r["end"])
    )

    # A few filers tag share counts in millions rather than units.
    if latest_shares["val"] < MILLION:
        raise DataError("Diluted share count is tagged in an unexpected unit")

    cik = int(facts["cik"])
    accn = latest["accn"]
    return {
        "name": submissions["name"],
        "ticker": submissions["tickers"][0] if submissions.get("tickers") else "",
        "cik": cik,
        "industry": submissions.get("sicDescription", ""),
        "period_end": end,
        "source_form": latest["form"],
        "source_filed": latest["filed"],
        "source_url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn.replace('-', '')}/{accn}-index.htm",
        "history": history,
        "ttm": ttm,
        "balance": balance,
        "diluted_shares": round(latest_shares["val"] / MILLION, 2),
        "shares_period_end": newest,
        "notes": notes,
    }


def load_company(cik: int, cache_dir: Path | None = None) -> dict:
    key = f"CIK{cik:010d}"
    facts = fetch_json(f"/api/xbrl/companyfacts/{key}.json", cache_dir)
    submissions = fetch_json(f"/submissions/{key}.json", cache_dir)
    return normalise(facts, submissions)
