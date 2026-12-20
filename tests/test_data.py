import json
from pathlib import Path

import pytest

from equity_valuation import edgar, forecast
from equity_valuation.pipeline import UNIVERSE, recent_growth, summary

DATA = json.loads((Path(__file__).parents[1] / "web" / "data.json").read_text())


def fact(val, end, start=None, form="10-K", filed="2025-02-01"):
    row = {"val": val, "end": end, "form": form, "filed": filed, "accn": "0000000001-25-000001"}
    return {**row, "start": start} if start else row


def gaap(**tags):
    return {t: {"units": {"USD": rows}} for t, rows in tags.items()}


def test_restated_figure_replaces_the_original():
    g = gaap(Revenues=[
        fact(100, "2023-12-31", "2023-01-01", filed="2024-02-01"),
        fact(95, "2023-12-31", "2023-01-01", filed="2025-02-01"),
    ])
    assert edgar.annual_flows(g, ["Revenues"])["2023-12-31"]["val"] == 95


def test_quarters_are_not_mistaken_for_years():
    g = gaap(Revenues=[fact(25, "2023-12-31", "2023-10-01")])
    assert edgar.annual_flows(g, ["Revenues"]) == {}


def test_trailing_year_rolls_forward():
    g = gaap(Revenues=[
        fact(100, "2024-12-31", "2024-01-01"),
        fact(45, "2024-06-30", "2024-01-01", "10-Q", "2024-08-01"),
        fact(60, "2025-06-30", "2025-01-01", "10-Q", "2025-08-01"),
        fact(31, "2025-06-30", "2025-04-01", "10-Q", "2025-08-01"),
    ])
    assert edgar.trailing_flow(g, ["Revenues"], "2025-06-30") == 115


def test_trailing_year_is_missing_rather_than_guessed():
    g = gaap(Revenues=[fact(60, "2025-06-30", "2025-01-01", "10-Q")])
    assert edgar.trailing_flow(g, ["Revenues"], "2025-06-30") is None


def test_financial_companies_are_refused():
    with pytest.raises(edgar.DataError, match="Banks"):
        edgar.normalise({"facts": {}}, {"sic": "6021"})


def test_backtest_uses_only_the_past():
    history = [100 * 1.1 ** i for i in range(12)]
    base = forecast.backtest({"X": history})
    flat = base["median_error"]["Last year's growth, held flat"]
    assert flat[1] == flat[5] == 0  # constant growth is forecast exactly
    assert base["tests"] == {1: 8, 3: 6, 5: 4}


def test_published_dataset_is_complete():
    assert set(DATA["companies"]) == set(UNIVERSE)


@pytest.mark.parametrize("ticker", UNIVERSE)
def test_published_company_is_plausible(ticker):
    c = DATA["companies"][ticker]
    t, a = c["ttm"], c["assumptions"]
    assert c["cik"] == UNIVERSE[ticker]
    assert 0 < t["ebit"] < t["revenue"]
    assert 0.04 < a["wacc"] < 0.16
    assert len(c["history"]) >= 10
    years = [h["end"][:4] for h in c["history"]]
    assert len(years) == len(set(years))
    # The trailing year should be near the last full year, so a bad tag stands out.
    assert 0.7 < t["revenue"] / c["history"][-1]["revenue"] < 2.0
    assert -0.1 < recent_growth(c) < 1.5
    assert summary(c)["per_share"] > 0


@pytest.mark.parametrize(
    "value, expected",
    [
        ("Jane Doe jane@example.com", "Jane Doe jane@example.com"),
        ("Jane Doe\njane@example.com\n", "Jane Doe jane@example.com"),  # pasted on two lines
        ("  \n", "equity-valuation-demo"),
    ],
)
def test_user_agent_is_a_valid_header(monkeypatch, value, expected):
    monkeypatch.setenv("SEC_USER_AGENT", value)
    assert edgar.user_agent() == expected
