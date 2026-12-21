"""Command line: ``python -m taxi_demand <command>``."""
from __future__ import annotations

import argparse

from .data import drop_dst_artifacts, load_hourly, make_synthetic
from .forecast import fit_and_forecast
from .intervals import backtest_intervals
from .validate import compare_schemes


def cmd_make_sample(args) -> None:
    make_synthetic(args.year, args.seed).to_csv(args.out, index=False)
    print(f"wrote {args.out}")


def cmd_backtest(args) -> None:
    df = drop_dst_artifacts(load_hourly(args.data))
    overrides = {"n_estimators": args.trees} if args.trees else {}
    print(f"{df['trips'].notna().sum():,} labelled hours\n")
    table = compare_schemes(df, include_day_ids=args.day_ids, **overrides)
    print("Point forecast, 5-fold, by what is held out:")
    print(table.round({"baseline_rmse": 0, "model_rmse": 0, "model_wape": 4, "model_bias": 4}).to_string())
    if not args.no_intervals:
        res = backtest_intervals(df, coverage=args.coverage, **overrides)
        print(f"\n{args.coverage:.0%} band on held-out weeks:")
        print(res.summary.round(3).to_string())


def cmd_forecast(args) -> None:
    overrides = {"n_estimators": args.trees} if args.trees else {}
    out = fit_and_forecast(load_hourly(args.data), coverage=args.coverage, **overrides)
    out.to_csv(args.out, index=False)
    print(f"wrote {len(out):,} forecast hours to {args.out}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="taxi_demand", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("make-sample", help="write a synthetic year of hourly data")
    p.add_argument("--out", default="data/sample_hourly.csv")
    p.add_argument("--year", type=int, default=2018)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_make_sample)

    p = sub.add_parser("backtest", help="score the model under three validation schemes")
    p.add_argument("--data", default="data/sample_hourly.csv")
    p.add_argument("--coverage", type=float, default=0.8)
    p.add_argument("--trees", type=int, help="override the number of trees (smaller is faster)")
    p.add_argument("--day-ids", action="store_true",
                   help="add features that identify the calendar day (see docs/model_card.md)")
    p.add_argument("--no-intervals", action="store_true")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("forecast", help="forecast the rows whose trips are missing")
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="forecast.csv")
    p.add_argument("--coverage", type=float, default=0.8)
    p.add_argument("--trees", type=int)
    p.set_defaults(func=cmd_forecast)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
