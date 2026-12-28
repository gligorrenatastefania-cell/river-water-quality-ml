"""Figures for the README (static PNGs, light background)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import PROCESSED, RESULTS_DIR, THRESHOLD_NO3N
from .features import load_dataset
from .landcover import LANDCOVER

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, TEXT, TEXT2, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"
SEQ = ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96"]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titlecolor": TEXT, "axes.titleweight": "bold",
})


def accuracy_bars(metrics: dict, path) -> None:
    order = ["field probe only", "field probe + season", "location only", "land cover only",
             "field probe + season + location", "field probe + season + location + land cover",
             "... + upstream land + recent rain", "nearest stations (no measurements)"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    for ax, key, title in [(axes[0], "A_new_stations", "A. Stations the model has never seen"),
                           (axes[1], "B_new_regions", "B. Regions (~200 km) the model has never seen")]:
        vals = [metrics[key][k]["roc_auc"]["mean"] for k in order]
        errs = [metrics[key][k]["roc_auc"]["std"] for k in order]
        colors = [BLUE] * (len(order) - 1) + [GRAY]
        y = np.arange(len(order))[::-1]
        ax.barh(y, np.array(vals) - 0.5, left=0.5, height=0.55, color=colors, xerr=errs,
                error_kw={"ecolor": TEXT2, "elinewidth": 1, "capsize": 2})
        for yi, v, e in zip(y, vals, errs):
            ax.text(v + e + 0.012, yi, f"{v:.2f}", va="center", color=TEXT)
        ax.set_xlim(0.5, 1.0)
        ax.set_title(title, loc="left")
        ax.set_xlabel("ROC-AUC (0.5 = coin flip, 1 = perfect)")
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(np.arange(len(order))[::-1], order)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def screening_curves(oof: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    y = oof["high"].to_numpy()
    for name, color in [("field probe + season", ORANGE), ("location only", AQUA),
                        ("... + upstream land + recent rain", BLUE)]:
        s = oof[name].to_numpy()
        order = np.argsort(-s)
        caught = np.cumsum(y[order]) / y.sum()
        sent = np.arange(1, len(s) + 1) / len(s)
        (line,) = ax.plot(sent * 100, caught * 100, color=color, linewidth=2)
        i = np.searchsorted(caught, 0.9)
        label = "full model (location, land cover, upstream, rain)" if name.startswith("...") else name
        line.set_label(f"{label}: {sent[i]:.0%}")
    ax.legend(title="Share of samples sent to the lab to catch 90%", frameon=False, loc="lower right", fontsize=9)
    ax.plot([0, 100], [0, 100], color=GRAY, linewidth=1, linestyle="--")
    ax.axhline(90, color=GRID, linewidth=1)
    ax.set_xlabel("Samples sent to the lab (%), highest-risk first")
    ax.set_ylabel("High-nitrate samples caught (%)")
    ax.set_title("A. New stations: how many lab tests to catch 90%?", loc="left")
    ax.set_xlim(0, 100); ax.set_ylim(0, 101)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def station_map(df: pd.DataFrame, path) -> None:
    st = df.groupby("station").agg(lat=("lat", "first"), lon=("lon", "first"), share=("high", "mean"))
    bins = [-0.001, 0.0, 0.1, 0.3, 0.6, 1.0]
    labels = ["none", "up to 10%", "10-30%", "30-60%", "over 60%"]
    st["cls"] = pd.cut(st["share"], bins, labels=labels)
    fig, ax = plt.subplots(figsize=(11, 5))
    for lab, color, size in zip(labels, ["#dddddd"] + SEQ[1:], [2, 3, 4, 5, 6]):
        part = st[st["cls"] == lab]
        ax.scatter(part["lon"], part["lat"], s=size, c=color, linewidths=0, label=f"{lab} ({len(part):,})")
    ax.set_title(f"Share of samples above {THRESHOLD_NO3N:.2f} mg/L nitrate-N, per monitoring station",
                 loc="left")
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.set_aspect("equal")
    ax.legend(title="samples above the line", frameon=False, markerscale=3, loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def yearly_share(df: pd.DataFrame, path) -> None:
    g = df.groupby("year").agg(share=("high", "mean"), n=("high", "size"))
    g = g[g["n"] >= 2000]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(g.index, g["share"] * 100, color=BLUE, linewidth=2)
    ax.set_ylabel("% of samples above the line")
    ax.set_title("Share of high-nitrate samples by year (the mix of stations changes over time)", loc="left")
    ax.set_ylim(0, None)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    metrics = json.loads((RESULTS_DIR / "metrics.json").read_text())
    df = load_dataset(PROCESSED, LANDCOVER)
    oof = pd.read_parquet(RESULTS_DIR / "oof_new_stations.parquet")
    accuracy_bars(metrics, RESULTS_DIR / "accuracy.png")
    screening_curves(oof, RESULTS_DIR / "screening.png")
    station_map(df, RESULTS_DIR / "station_map.png")
    yearly_share(df, RESULTS_DIR / "yearly_share.png")
    print("figures written to", RESULTS_DIR)


if __name__ == "__main__":
    main()
