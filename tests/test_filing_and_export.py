import json
from pathlib import Path
from types import SimpleNamespace

import openpyxl
import pytest

from equity_valuation.export import write_model
from equity_valuation.filing import analyse, extract_mdna, read_text

BODY = "Revenue grew 12 percent because unit volumes rose in every region. " * 60
TEXT = (
    "Table of contents\nItem 7. Management's Discussion and Analysis 31\nItem 7A. Quantitative 45\n"
    f"Part II\nItem 7. Management’s Discussion and Analysis\n{BODY}\nItem 7A. Quantitative disclosures\nrates"
)


def test_skips_the_table_of_contents():
    section = extract_mdna(TEXT)
    assert len(section) > 2000 and "disclosures" not in section


def test_missing_section_is_an_error():
    with pytest.raises(ValueError):
        extract_mdna("Nothing here")


def test_reads_html(tmp_path):
    page = tmp_path / "f.htm"
    page.write_text("<style>x{}</style><p>Costs&nbsp;rose</p><p>Sales &amp; mix</p>")
    assert "Costs rose" in read_text(page) and "Sales & mix" in read_text(page) and "x{}" not in read_text(page)


def test_invented_quotes_are_dropped():
    reply = {"findings": [
        {"driver": "growth", "quote": "unit volumes rose in every region"},
        {"driver": "margin", "quote": "margins will double over the next two years"},
        {"driver": "risk", "quote": "Revenue"},
    ]}
    message = SimpleNamespace(content=[SimpleNamespace(type="text", text=f"```json\n{json.dumps(reply)}\n```")])
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **_: message))
    result = analyse(TEXT, client=client)
    assert [f["driver"] for f in result["findings"]] == ["growth"]
    assert result["dropped_unverified"] == 2


def test_excel_model_uses_formulas(tmp_path):
    data = json.loads((Path(__file__).parents[1] / "web" / "data.json").read_text())
    sheet = openpyxl.load_workbook(write_model(data["companies"]["AAPL"], tmp_path / "m.xlsx"))["DCF"]
    assert all(str(sheet[c].value).startswith("=") for c in ("C7", "L14", "B20", "B28"))
