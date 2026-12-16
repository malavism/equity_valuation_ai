"""Cost of capital: CAPM cost of equity, blended at market weights."""

from __future__ import annotations

EQUITY_RISK_PREMIUM = 0.045  # assumption, editable in the app
CREDIT_SPREAD = 0.01  # assumption: large investment-grade borrowers


def raw_beta(stock: list[float], market: list[float]) -> float:
    """OLS slope of stock returns on market returns."""
    n = len(stock)
    if n != len(market) or n < 24:
        raise ValueError("Need at least 24 matched monthly returns")
    ms, mm = sum(stock) / n, sum(market) / n
    cov = sum((s - ms) * (m - mm) for s, m in zip(stock, market, strict=True))
    return cov / sum((m - mm) ** 2 for m in market)


def blume(beta: float) -> float:
    """Historic betas drift towards 1, so shrink the estimate by a third."""
    return 2 / 3 * beta + 1 / 3


def wacc(risk_free, beta, erp, cost_of_debt, tax, equity, debt) -> float:
    total = equity + debt
    cost_of_equity = risk_free + beta * erp
    return cost_of_equity * equity / total + cost_of_debt * (1 - tax) * debt / total
