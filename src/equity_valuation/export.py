"""Excel model with live formulas, so a reviewer can change inputs and audit the maths."""

from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .pipeline import bridge_for

INPUT = Font(name="Arial", size=10, color="0000FF")  # blue: typed inputs
PLAIN = Font(name="Arial", size=10)  # black: formulas
BOLD = Font(name="Arial", size=10, bold=True)
TITLE = Font(name="Arial", size=14, bold=True)
NOTE = Font(name="Arial", size=9, italic=True, color="595959")
HEAD = PatternFill("solid", fgColor="DCE6F1")
PCT, USD, PER_SHARE = "0.0%", "#,##0;(#,##0);-", "$#,##0.00"


def write_model(c: dict, path: Path) -> Path:
    a, bridge = c["assumptions"], bridge_for(c)
    book = Workbook()
    inp = book.active
    inp.title = "Inputs"
    inp["A1"], inp["A1"].font = f"{c['name']} ({c['ticker']})", TITLE
    inp["A2"] = f"USD millions unless stated. Trailing year to {c['period_end']}. Blue cells are inputs."
    inp["A2"].font = NOTE
    source = f"SEC {c['source_form']} filed {c['source_filed']}"
    lines = [
        ("Revenue, trailing year", c["ttm"]["revenue"], USD, source),
        ("Revenue growth, year 1", a["growth"], PCT, "Three-year annualised growth, kept within -5% to 30%"),
        ("Terminal growth", a["terminal_growth"], PCT, "Assumption"),
        ("Operating margin, trailing", a["margin_start"], PCT, source),
        ("Operating margin, year 10", a["margin_end"], PCT, "Assumption: holds at the trailing level"),
        ("Tax rate", a["tax"], PCT, "Trailing effective rate, kept within 15% to 27%"),
        ("D&A / revenue", a["da_pct"], PCT, source),
        ("Capex / revenue, trailing", a["capex_pct"], PCT, source),
        ("Working capital / new revenue", a["nwc_pct"], PCT, "Operating working capital, floored at zero"),
        ("Return on new capital (RONIC)", a["ronic"], PCT, "Assumption"),
        ("WACC", a["wacc"], PCT, "CAPM at market weights; see methodology"),
        ("Cash and marketable securities", bridge.cash, USD, source),
        ("Private equity stakes", bridge.investments, USD, source + ", carrying value"),
        ("Debt", bridge.debt, USD, source),
        ("Noncontrolling interests", bridge.minority, USD, source),
        ("Preferred stock", bridge.preferred, USD, source),
        ("Diluted shares (millions)", bridge.shares, "#,##0.0", source),
        ("Share price (USD)", c["price"], PER_SHARE, f"Yahoo Finance, {c['price_date']}"),
    ]
    for column, label in enumerate(("Input", "Value", "Source"), 1):
        cell = inp.cell(4, column, label)
        cell.font, cell.fill = BOLD, HEAD
    for row, (label, number, style, note) in enumerate(lines, 5):
        inp.cell(row, 1, label).font = PLAIN
        cell = inp.cell(row, 2, number)
        cell.font, cell.number_format = INPUT, style
        inp.cell(row, 3, note).font = NOTE
    names = ("rev", "g1", "gt", "m0", "m1", "tax", "da", "capex", "nwc", "ronic", "wacc",
             "cash", "inv", "debt", "minority", "pref", "shares", "price")
    ref = {n: f"Inputs!$B${r}" for r, n in enumerate(names, 5)}

    s = book.create_sheet("DCF")
    s["A1"], s["A1"].font = "Discounted cash flow", TITLE
    s["A2"], s["A2"].font = "USD millions. Cash flows are discounted from mid-year.", NOTE
    s["A3"], s["A3"].font = "Capex / revenue, year 10", PLAIN
    s["B3"] = (f"={ref['da']}+{ref['m1']}*(1-{ref['tax']})*{ref['gt']}/{ref['ronic']}"
               f"-{ref['nwc']}*{ref['gt']}/(1+{ref['gt']})")
    s["B3"].number_format = PCT
    labels = ["Year", "Revenue growth", "Revenue", "Operating margin", "Operating profit", "Less tax",
              "Plus D&A", "Less capex", "Less working capital", "Free cash flow",
              "Discount factor", "Present value"]
    for row, label in enumerate(labels, 5):
        s.cell(row, 1, label).font = BOLD if label in ("Year", "Free cash flow", "Present value") else PLAIN
    s["B5"], s["B7"], s["B8"] = "Trailing", f"={ref['rev']}", f"={ref['m0']}"
    s["B9"] = "=B7*B8"
    for t in range(1, 11):
        k, p = get_column_letter(t + 2), get_column_letter(t + 1)
        s[f"{k}5"] = t
        s[f"{k}6"] = f"={ref['g1']}+({ref['gt']}-{ref['g1']})*({k}5-1)/9"
        s[f"{k}7"] = f"={p}7*(1+{k}6)"
        s[f"{k}8"] = f"={ref['m0']}+({ref['m1']}-{ref['m0']})*{k}5/10"
        s[f"{k}9"] = f"={k}7*{k}8"
        s[f"{k}10"] = f"=-MAX({k}9,0)*{ref['tax']}"
        s[f"{k}11"] = f"={k}7*{ref['da']}"
        s[f"{k}12"] = f"=-{k}7*({ref['capex']}+($B$3-{ref['capex']})*{k}5/10)"
        s[f"{k}13"] = f"=-({k}7-{p}7)*{ref['nwc']}"
        s[f"{k}14"] = f"=SUM({k}9:{k}13)"
        s[f"{k}15"] = f"=1/(1+{ref['wacc']})^({k}5-0.5)"
        s[f"{k}16"] = f"={k}14*{k}15"
    for row in range(5, 17):
        for column in range(1, 13):
            cell = s.cell(row, column)
            cell.font = BOLD if row in (5, 14, 16) else PLAIN
            if row == 5:
                cell.fill = HEAD
                if column > 1:
                    cell.alignment = Alignment(horizontal="right")
            elif column > 1:
                cell.number_format = PCT if row in (6, 8) else "0.000" if row == 15 else USD

    result = [
        ("Present value of forecast", "=SUM(C16:L16)", USD),
        ("Terminal value at year 10",
         f"=(L9+L10)*(1+{ref['gt']})*(1-{ref['gt']}/{ref['ronic']})/({ref['wacc']}-{ref['gt']})", USD),
        ("Present value of terminal value", "=B20*L15", USD),
        ("Enterprise value", "=B19+B21", USD),
        ("Plus cash and securities", f"={ref['cash']}", USD),
        ("Plus private equity stakes", f"={ref['inv']}", USD),
        ("Less debt", f"=-{ref['debt']}", USD),
        ("Less noncontrolling and preferred", f"=-{ref['minority']}-{ref['pref']}", USD),
        ("Equity value", "=SUM(B22:B26)", USD),
        ("Value per share (USD)", f"=B27/{ref['shares']}", PER_SHARE),
        ("Share price (USD)", f"={ref['price']}", PER_SHARE),
        ("Value relative to price", "=B28/B29-1", PCT),
        ("Terminal share of enterprise value", "=B21/B22", PCT),
    ]
    s["A18"], s["A18"].font = "Valuation", BOLD
    for row, (label, formula, style) in enumerate(result, 19):
        strong = label in ("Enterprise value", "Equity value", "Value per share (USD)")
        s.cell(row, 1, label).font = BOLD if strong else PLAIN
        cell = s.cell(row, 2, formula)
        cell.font, cell.number_format = BOLD if strong else PLAIN, style

    h = book.create_sheet("History")
    heads = ["Year end", "Revenue", "Operating profit", "Net income", "D&A", "Operating cash flow", "Capex",
             "Filing accession"]
    keys = ["end", "revenue", "ebit", "net_income", "da", "cfo", "capex", "accn"]
    for column, label in enumerate(heads, 1):
        cell = h.cell(1, column, label)
        cell.font, cell.fill = BOLD, HEAD
        h.column_dimensions[get_column_letter(column)].width = 20
    for row, record in enumerate(c["history"], 2):
        for column, key in enumerate(keys, 1):
            cell = h.cell(row, column, record[key])
            cell.font = PLAIN
            if 1 < column < 8:
                cell.number_format = USD

    inp.column_dimensions["A"].width, inp.column_dimensions["B"].width = 34, 16
    inp.column_dimensions["C"].width = 58
    s.column_dimensions["A"].width = 36
    for column in range(2, 13):
        s.column_dimensions[get_column_letter(column)].width = 13
    s.freeze_panes, h.freeze_panes = "B6", "B2"
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)
    return path
