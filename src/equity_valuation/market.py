"""Prices and betas from Yahoo Finance's public chart endpoint (unofficial)."""

from __future__ import annotations

import json
import time
import urllib.request
from datetime import datetime, timezone
from itertools import pairwise

from .capital import raw_beta

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}?range={}&interval={}"


def _chart(symbol: str, span: str, interval: str) -> dict:
    request = urllib.request.Request(
        URL.format(symbol.replace("^", "%5E"), span, interval),
        headers={"User-Agent": "equity-valuation-demo"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.load(response)
    time.sleep(0.2)
    return data["chart"]["result"][0]


def last_price(symbol: str) -> dict:
    meta = _chart(symbol, "5d", "1d")["meta"]
    if meta.get("currency") not in ("USD", None):
        raise ValueError(f"{symbol} trades in {meta['currency']}, not USD")
    stamp = datetime.fromtimestamp(meta["regularMarketTime"], timezone.utc)
    return {"price": meta["regularMarketPrice"], "date": stamp.date().isoformat()}


def monthly_returns(symbol: str) -> dict[str, float]:
    """Five years of complete calendar months, keyed by month."""
    result = _chart(symbol, "5y", "1mo")
    closes = result["indicators"]["adjclose"][0]["adjclose"]
    months = {}
    for stamp, close in zip(result["timestamp"], closes, strict=True):
        if close:
            # Month bars start at midnight in New York, which is the same UTC day.
            months[datetime.fromtimestamp(stamp, timezone.utc).strftime("%Y-%m")] = close
    current = datetime.now(timezone.utc).strftime("%Y-%m")
    keys = sorted(k for k in months if k != current)
    return {b: months[b] / months[a] - 1 for a, b in pairwise(keys)}


def beta(symbol: str, market: dict[str, float]) -> float:
    stock = monthly_returns(symbol)
    shared = sorted(set(stock) & set(market))
    return raw_beta([stock[k] for k in shared], [market[k] for k in shared])


def risk_free_rate() -> float:
    """Ten-year US Treasury yield."""
    return last_price("^TNX")["price"] / 100
