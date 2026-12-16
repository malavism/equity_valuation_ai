"""The website must give the same answers as the Python engine."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from equity_valuation.dcf import Assumptions, monte_carlo, sensitivity, value
from equity_valuation.pipeline import bridge_for, summary

ROOT = Path(__file__).parents[1]
SCRIPT = """
import { readFileSync } from "node:fs";
import * as e from "./web/engine.js";
const data = JSON.parse(readFileSync("web/data.json"));
const out = {};
for (const [t, c] of Object.entries(data.companies)) {
  const a = c.assumptions, b = e.bridgeFor(c), r = c.ttm.revenue;
  const v = e.value(r, a, b), mc = e.monteCarlo(r, a, b, 300);
  out[t] = [v.per_share, v.exit_multiple, v.terminal_share, ...Object.values(e.scenarios(r, a, b)),
    e.impliedGrowth(r, a, b, c.price), ...e.sensitivity(r, a, b, [0.08, 0.1], [0.02, 0.03]).flat(),
    mc[0], mc[150], mc[299]];
}
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed")
def test_browser_engine_matches_python():
    run = subprocess.run(["node", "--input-type=module", "-e", SCRIPT], cwd=ROOT,
                         capture_output=True, text=True, check=True)
    browser = json.loads(run.stdout)
    data = json.loads((ROOT / "web" / "data.json").read_text())
    for ticker, c in data["companies"].items():
        a, b, r = Assumptions(**c["assumptions"]), bridge_for(c), c["ttm"]["revenue"]
        v, s = value(r, a, b), summary(c)
        mc = monte_carlo(r, a, b, draws=300)
        grid = sensitivity(r, a, b, [0.08, 0.10], [0.02, 0.03])
        expected = [v["per_share"], v["exit_multiple"], v["terminal_share"], s["bear"], s["base"], s["bull"],
                    s["implied_growth"], *grid[0], *grid[1], mc[0], mc[150], mc[299]]
        for js, py in zip(browser[ticker], expected, strict=True):
            assert js == (None if py is None else pytest.approx(py, rel=1e-9)), ticker
