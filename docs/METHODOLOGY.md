# Method

All figures are USD millions unless stated.

## Data

Financials come from the SEC's XBRL API. Three details matter:

- **Different labels.** Companies tag the same line differently, so each item has an ordered list of tags. If a
  company reports depreciation and intangible amortization separately, they are added together.
- **Restatements.** When a period appears in several filings, the latest filing wins.
- **Trailing twelve months.** Last full year, plus this year to date, minus the same part of last year. If any piece
  is missing the figure is left blank, not estimated. The one exception is depreciation that a company tags only
  annually; the app says so when that happens.

## Forecast

Revenue growth starts at the three-year annualised rate, kept between −5% and 30%, and moves in a straight line to
terminal growth by year 10. Operating margin and capital spending also move in straight lines.

```
free cash flow = operating profit × (1 − tax) + D&A − capex − working capital × change in revenue
```

Stock compensation is already deducted in operating profit and is not added back. Working capital needs are floored
at zero, so a company is never credited with cash for growing.

## Terminal value

Growth in perpetuity has to be funded. The share of after-tax operating profit reinvested is `g / RONIC`, where RONIC
is the return on new capital:

```
terminal value = NOPAT₁₁ × (1 − g / RONIC) / (WACC − g)
```

Capital spending converges to exactly this level in year 10, so cash flow does not jump at the boundary. If RONIC
equals WACC, extra growth adds no value, which is a tested property of the engine.

## Discounting and the equity bridge

Cash flows are discounted from the middle of each year, and the terminal value uses the same timing. Equity value is
enterprise value plus cash, marketable securities and private equity stakes at carrying value, less debt,
noncontrolling interests and preferred stock. Shares are the latest diluted weighted average.

## Cost of capital

| Input | Source |
|---|---|
| Risk-free rate | Ten-year US Treasury yield |
| Beta | Five years of monthly returns against the S&P 500, adjusted: ⅔ × raw + ⅓ |
| Equity risk premium | 4.5%, an assumption |
| Cost of debt | Risk-free rate plus 1%, an assumption |
| Weights | Market value of equity, book value of debt |

## Reverse DCF

Bisection finds the first-year growth that makes value per share equal the price, between −30% and 100%, with every
other input fixed. It answers "what must be true", so it depends on those inputs. A higher margin needs less growth.

## Uncertainty

- **Scenarios** shift first-year growth by 3 points, the final margin by a tenth of itself, and WACC by half a point.
- **Simulation** draws those inputs and terminal growth from independent normal distributions. Real inputs are
  correlated, so the true spread is probably wider. It measures sensitivity, not the odds of a share price.

## Known weak points

- D&A stays a fixed share of revenue. Companies in a capital spending surge, such as Amazon, Alphabet, Meta and
  Microsoft, will see it rise and squeeze margins, which the defaults do not show.
- Value is as of the last balance sheet and is not rolled forward to the price date.
- Tax uses the trailing effective rate, kept between 15% and 27%.
- Low betas give low discount rates. Check Coca-Cola, PepsiCo and Procter & Gamble against your own view.
- Private equity stakes are at carrying value, which can lag what they would sell for.

## AI filing reader

`valuation filing` sends the management discussion section of a 10-K to Claude and asks for findings with exact
quotes. Each quote is then searched for in the filing. Findings that fail are dropped and counted. The results never
feed into the valuation automatically.

## Version 1

The first version (May 2025) was a Streamlit prototype. A review found that forecasts could not run, fetched
statements were transposed, the balance sheet used the oldest year, and the DCF counted the last reported year as
the first forecast year. Version 2 is a rewrite, with a regression test on the timing error.
