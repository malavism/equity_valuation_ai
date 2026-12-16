# Equity valuation from SEC filings

**What growth does a share price assume, and do you believe it?**

This project reads company filings from the SEC, builds a discounted cash flow (DCF) model, and then runs it
backwards to find the revenue growth a share price needs. It covers 23 large US companies.

**[Open the live app](https://malavism.github.io/equity_valuation_ai/)** · [Method](docs/METHODOLOGY.md) · [Excel models](web/models)

![The app showing Apple: the growth its share price needs against a base case](docs/screenshot.png)

## What it does

| | |
|---|---|
| **Reverse DCF** | Solves for the growth that makes the model equal the market price |
| **DCF** | Ten-year forecast, mid-year discounting, terminal growth tied to the reinvestment that funds it |
| **Live assumptions** | Every input is a slider, and the whole page recalculates in the browser |
| **Risk views** | Bear and bull cases, WACC and terminal growth grid, 2,000-draw simulation |
| **Excel models** | One workbook per company with live formulas, for checking by hand |
| **Forecast backtest** | Tests the default growth rule on up to 338 past company-years, using only what was known then |
| **AI filing reader** | Claude extracts valuation drivers from a 10-K; any finding whose quote is not in the filing is dropped |

## How it works

```mermaid
flowchart LR
  SEC[SEC EDGAR filings] --> N[Clean and trail to 12 months]
  Y[Prices and betas] --> W[Cost of capital]
  N --> D[Python DCF engine]
  W --> D
  D --> J[data.json] --> S[Static site, JavaScript engine]
  D --> X[Excel models]
  D <-. parity test .-> S
```

The site has no server. The Python engine is the reference, the JavaScript engine mirrors it, and a test compares
them on every company to nine significant figures.

## Run it

```bash
git clone https://github.com/malavism/equity_valuation_ai.git
cd equity_valuation_ai
pip install -e ".[dev]"

valuation show ISRG                     # one company in the terminal
python -m http.server -d web            # the site, at localhost:8000
valuation refresh                       # rebuild from the latest filings
pytest                                  # run the tests
```

To read a 10-K with Claude, download the filing from the SEC, then:

```bash
pip install -e ".[ai]"
export ANTHROPIC_API_KEY=...
valuation filing path/to/10-k.htm
```

## What the backtest found

Median gap between forecast and reported revenue:

| Rule | 1 year | 3 years | 5 years |
|---|---|---|---|
| Last year's growth, held flat | 4.8% | 15.7% | 23.6% |
| Last year's growth, fading | 4.8% | 14.2% | 19.3% |
| **Three-year growth, fading (default)** | **4.8%** | **14.2%** | **18.0%** |
| Half three-year growth, half 5%, fading | 5.2% | 13.3% | 19.4% |

Fading growth matters more the further out you forecast. The sample is today's large companies, so it has
survivorship bias, and the default was chosen on the same data that it is scored on. Read the gaps as indicative.

## Limits

- The defaults are mechanical starting points, not a view on any company.
- Margins stay at the trailing level unless changed, and operating leases are not counted as debt.
- Banks, insurers and REITs are excluded because they need a different model.
- Prices and betas come from Yahoo Finance's unofficial chart endpoint.

The [method note](docs/METHODOLOGY.md) explains each choice and its weak points.

## Project layout

```
src/equity_valuation/
  edgar.py      SEC data: tag fallbacks, restatements, trailing twelve months
  dcf.py        valuation engine: DCF, reverse DCF, scenarios, simulation
  capital.py    beta and cost of capital
  forecast.py   growth rules and their backtest
  market.py     prices and returns
  pipeline.py   default assumptions and the published dataset
  export.py     Excel models with live formulas
  filing.py     10-K reader with quote checking
web/            the site
tests/          engine, data, parity and export tests
```

For education and portfolio use. Not investment advice. [MIT licence](LICENSE).
