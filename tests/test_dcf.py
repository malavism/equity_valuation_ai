from dataclasses import replace

import pytest

from equity_valuation import capital
from equity_valuation.dcf import (
    Assumptions,
    Bridge,
    implied_growth,
    monte_carlo,
    project,
    scenarios,
    sensitivity,
    value,
)

A = Assumptions(growth=0.08, terminal_growth=0.025, margin_start=0.25, margin_end=0.28, tax=0.2,
                da_pct=0.04, capex_pct=0.07, nwc_pct=0.05, ronic=0.2, wacc=0.09)
B = Bridge(cash=50, investments=10, debt=120, minority=5, preferred=1, shares=100)


def test_steady_state_matches_closed_form():
    """With flat inputs the whole DCF must collapse to one growing perpetuity."""
    g, w, ronic, nopat = 0.03, 0.09, 0.15, 1000 * 0.3 * 0.75
    a = Assumptions(g, g, 0.3, 0.3, 0.25, 0.05, 0, 0.04, ronic, w)
    from equity_valuation.dcf import terminal_capex_pct
    a = replace(a, capex_pct=terminal_capex_pct(a))
    expected = nopat * (1 + g) * (1 - g / ronic) / (w - g) * (1 + w) ** 0.5
    assert value(1000, a, B)["enterprise_value"] == pytest.approx(expected, rel=1e-12)


def test_first_cash_flow_is_next_year_not_last_year():
    first = project(1000, A)[0]
    assert first["revenue"] == pytest.approx(1080)
    assert first["discount"] == pytest.approx(1.09 ** -0.5)


def test_final_year_reinvestment_equals_growth_over_ronic():
    last = project(1000, A)[-1]
    nopat = last["ebit"] - last["taxes"]
    assert last["fcf"] == pytest.approx(nopat * (1 - A.terminal_growth / A.ronic))


def test_growth_adds_no_value_when_ronic_equals_wacc():
    a = replace(A, growth=0.0, ronic=A.wacc, nwc_pct=0.0)
    low = value(1000, replace(a, terminal_growth=0.0), B)
    nopat = low["rows"][-1]["ebit"] - low["rows"][-1]["taxes"]
    for g in (0.0, 0.02, 0.04):
        perpetuity = nopat * (1 - g / a.ronic) / (a.wacc - g)
        assert perpetuity == pytest.approx(nopat / a.wacc)


def test_bridge():
    r = value(1000, A, B)
    assert r["equity_value"] == pytest.approx(r["enterprise_value"] + 50 + 10 - 120 - 5 - 1)
    assert r["per_share"] == pytest.approx(r["equity_value"] / 100)


@pytest.mark.parametrize("wacc", [0.025, 0.02, 0.034])
def test_rejects_wacc_too_close_to_growth(wacc):
    with pytest.raises(ValueError):
        value(1000, replace(A, wacc=wacc), B)


def test_sensitivity_directions_and_gaps():
    grid = sensitivity(1000, A, B, [0.03, 0.08, 0.10], [0.02, 0.03])
    assert grid[0][1] is None
    assert grid[1][0] > grid[2][0]
    assert grid[1][1] > grid[1][0]


def test_implied_growth_round_trip():
    price = value(1000, replace(A, growth=0.137), B)["per_share"]
    assert implied_growth(1000, A, B, price) == pytest.approx(0.137, abs=1e-9)
    assert implied_growth(1000, A, B, 1e9) is None


def test_scenarios_ordered_and_simulation_repeatable():
    s = scenarios(1000, A, B)
    assert s["bear"] < s["base"] < s["bull"]
    draws = monte_carlo(1000, A, B, draws=1500)
    assert draws == monte_carlo(1000, A, B, draws=1500) and draws == sorted(draws)
    assert draws[750] == pytest.approx(s["base"], rel=0.06)


def test_cost_of_capital():
    market = [((i * 37) % 11 - 5) / 100 for i in range(60)]
    assert capital.raw_beta([1.4 * m + 0.002 for m in market], market) == pytest.approx(1.4)
    assert capital.blume(1.0) == pytest.approx(1.0)
    assert capital.wacc(0.04, 1.0, 0.05, 0.05, 0.2, 80, 20) == pytest.approx(0.8 * 0.09 + 0.2 * 0.04)
