"""Starting growth rules, and a walk-forward test of which rule forecasts best."""

from __future__ import annotations

from statistics import median

TERMINAL = 0.025
HORIZONS = (1, 3, 5)
LONG_RUN = 0.05


def _cagr(values: list[float], years: int) -> float | None:
    if len(values) <= years or values[-1 - years] <= 0 or values[-1] <= 0:
        return None
    return (values[-1] / values[-1 - years]) ** (1 / years) - 1


def last_year(v):
    return _cagr(v, 1)


def three_year(v):
    return _cagr(v, 3)


def blended(v):
    """Half the three-year rate, half a 5% long-run anchor."""
    g = _cagr(v, 3)
    return None if g is None else 0.5 * g + 0.5 * LONG_RUN


RULES = {
    "Last year's growth, held flat": (last_year, False),
    "Last year's growth, fading": (last_year, True),
    "Three-year growth, fading": (three_year, True),
    "Half three-year growth, half 5%, fading": (blended, True),
}
DEFAULT_RULE = "Three-year growth, fading"


def extrapolate(base: float, growth: float, fade: bool, years: int, horizon=10) -> float:
    for t in range(years):
        step = growth + (TERMINAL - growth) * t / (horizon - 1) if fade else growth
        base *= 1 + step
    return base


def backtest(histories: dict[str, list[float]]) -> dict:
    """Forecast from every past year using only data known then; score the misses.

    Returns the median absolute percentage error by rule and horizon. Every
    rule is scored on the same company-years.
    """
    errors = {name: {h: [] for h in HORIZONS} for name in RULES}
    for revenue in histories.values():
        for cut in range(4, len(revenue)):
            known = revenue[:cut]
            starts = {name: rule(known) for name, (rule, _) in RULES.items()}
            if any(g is None for g in starts.values()):
                continue
            for h in HORIZONS:
                if cut + h > len(revenue):
                    continue
                actual = revenue[cut + h - 1]
                for name, (_, fade) in RULES.items():
                    guess = extrapolate(known[-1], starts[name], fade, h)
                    errors[name][h].append(abs(guess / actual - 1))
    return {
        "companies": len(histories),
        "tests": {h: len(errors[DEFAULT_RULE][h]) for h in HORIZONS},
        "median_error": {
            name: {h: round(median(e), 4) if e else None for h, e in by_h.items()}
            for name, by_h in errors.items()
        },
    }
