"""Draw the summary figure: error by validation scheme, and one held-out week with its band.

    python scripts/make_figures.py --data data/sample_hourly.csv --out docs/figures/summary_sample.png
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from taxi_demand.data import drop_dst_artifacts, load_hourly
from taxi_demand.intervals import backtest_intervals
from taxi_demand.validate import compare_schemes

MODEL, BASELINE, BAND = "#1F5FA8", "#6B6B6B", "#9DC3E6"


def draw(schemes: pd.DataFrame, intervals: pd.DataFrame, week_start: str, coverage: float = 0.8):
    """``schemes`` from compare_schemes, ``intervals`` from backtest_intervals(...).predictions."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.55]})

    x = range(len(schemes))
    for column, colour, label, marker in [("baseline_rmse", BASELINE, "hour-of-week average", "s"),
                                          ("model_rmse", MODEL, "model", "o")]:
        ax_a.plot(x, schemes[column], color=colour, marker=marker, lw=1.6, ms=5)
        ax_a.annotate(label, (x[-1], schemes[column].iloc[-1]), xytext=(0, 7), textcoords="offset points",
                      color=colour, ha="right", va="bottom")
    for i, value in enumerate(schemes["model_rmse"]):
        if i in (0, len(schemes) - 1):
            ax_a.annotate(f"{value:,.0f}", (i, value), xytext=(0, -11), textcoords="offset points",
                          color=MODEL, ha="center", va="top")
    ax_a.set_xticks(list(x), [s.replace(" ", "\n") for s in schemes.index])
    ax_a.set_xlim(-0.35, len(schemes) - 0.65)
    ax_a.set_ylim(0, schemes["baseline_rmse"].max() * 1.22)
    ax_a.set_ylabel("RMSE (trips per hour)")
    ax_a.set_xlabel("held out during training")
    ax_a.set_title("One model, three holdouts")

    start = pd.Timestamp(week_start)
    week = intervals[(intervals["timestamp"] >= start) & (intervals["timestamp"] < start + pd.Timedelta(days=7))]
    ax_b.fill_between(week["timestamp"], week["lower"] / 1000, week["upper"] / 1000, color=BAND, lw=0,
                      label=f"calibrated {coverage:.0%} band")
    ax_b.plot(week["timestamp"], week["p50"] / 1000, color=MODEL, lw=1.4, label="median forecast")
    ax_b.plot(week["timestamp"], week["actual"] / 1000, ls="none", marker="o", ms=2.6, color="black", label="actual")
    ax_b.xaxis.set_major_locator(mdates.DayLocator())
    ax_b.xaxis.set_major_formatter(mdates.DateFormatter("%a"))
    ax_b.set_ylim(0, week["upper"].max() / 1000 * 1.28)
    ax_b.set_ylabel("trips per hour (thousands)")
    ax_b.set_xlabel(f"week of {start:%B %-d}, not seen in training")
    ax_b.set_title("A held-out week")
    ax_b.legend(loc="upper left", ncols=3, handlelength=1.4, columnspacing=1.2, frameon=False)

    for ax in (ax_a, ax_b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=3.0)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/sample_hourly.csv")
    parser.add_argument("--out", default="docs/figures/summary_sample.png")
    parser.add_argument("--week", default="2018-06-11", help="Monday of the week to show")
    parser.add_argument("--trees", type=int)
    args = parser.parse_args()

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left"})
    overrides = {"n_estimators": args.trees} if args.trees else {}
    df = drop_dst_artifacts(load_hourly(args.data))
    fig = draw(compare_schemes(df, **overrides), backtest_intervals(df, **overrides).predictions, args.week)
    fig.savefig(args.out, dpi=300, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
