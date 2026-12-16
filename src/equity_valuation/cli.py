"""Command line: ``valuation refresh``, ``valuation show AAPL``, ``valuation filing 10k.htm``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import pipeline
from .export import write_model

DATA = Path("web/data.json")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="valuation", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    refresh = commands.add_parser("refresh", help="rebuild data and Excel models from the SEC")
    refresh.add_argument("--cache", type=Path, help="reuse SEC downloads from this folder")
    show = commands.add_parser("show", help="print one company's valuation")
    show.add_argument("ticker")
    read = commands.add_parser("filing", help="analyse a downloaded 10-K with Claude")
    read.add_argument("path", type=Path)
    args = parser.parse_args(argv)

    if args.command == "refresh":
        data = pipeline.build(DATA, cache=args.cache)
        for ticker, company in data["companies"].items():
            write_model(company, DATA.parent / "models" / f"{ticker}.xlsx")
        print(f"Wrote {len(data['companies'])} companies")
    elif args.command == "show":
        data = json.loads(DATA.read_text())
        ticker = args.ticker.upper()
        if ticker not in data["companies"]:
            parser.error(f"{ticker} is not covered. Choose from {', '.join(data['companies'])}")
        c = data["companies"][ticker]
        s = pipeline.summary(c)
        implied = s["implied_growth"]
        print(f"{c['name']} ({ticker}), trailing year to {c['period_end']}")
        print(f"  Price            ${c['price']:,.2f} on {c['price_date']}")
        print(f"  Value per share  ${s['per_share']:,.2f} ({s['upside']:+.0%} against price)")
        print(f"  Bear to bull     ${s['bear']:,.2f} to ${s['bull']:,.2f}")
        print(f"  Growth assumed   {c['assumptions']['growth']:.1%} in year 1")
        print("  Growth in price  " + (f"{implied:.1%} in year 1" if implied is not None else "outside -30% to 100%"))
    else:
        from .filing import analyse, read_text

        print(json.dumps(analyse(read_text(args.path)), indent=2))


if __name__ == "__main__":
    main()
