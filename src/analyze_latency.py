import os
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "results" / ".matplotlib"))

from timing import inverse, np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


RESULTS = ROOT / "results"


def summarize(trials, bounds):
    trials["drag_mae"] = (trials.estimated_k-trials.k).abs()
    trials["slope_mae"] = (trials.estimated_slope-trials.slope).abs()
    fields = ["low_mae_ms", "same_mae_ms", "high_mae_ms", "drag_mae", "slope_mae"]
    means = trials.groupby(["regime", "apex_sd_ms", "policy"])[fields].mean()
    means.to_csv(RESULTS / "latency_summary.csv")
    bounds.assign(feasible=bounds.lo.notna()).groupby(
        ["regime", "apex_bound_ms", "policy", "model"]
    ).agg(n=("seed", "size"), coverage=("covers", "mean"), feasible=("feasible", "mean"),
          median_width=("width", "median"), mean_width=("width", "mean")).to_csv(
              RESULTS / "latency_bounds_summary.csv")
    rng = np.random.default_rng(841)
    rows = []
    for (regime, sd), subset in trials.groupby(["regime", "apex_sd_ms"]):
        for metric in ("low_mae_ms", "drag_mae"):
            pivot = subset.groupby(["seed", "policy"])[metric].mean().unstack()
            indexes = rng.integers(0, len(pivot), (20000, len(pivot)))
            for policy in ("impact_only", "affine_endpoints", "affine_random", "constant_endpoints"):
                g = (pivot[policy]-pivot.affine_three).to_numpy()
                a, b = np.quantile(g[indexes].mean(axis=1), [0.025, .975])
                rows.append((regime, sd, metric, policy, g.mean(), a, b))
    pd.DataFrame(rows, columns=["regime", "apex_sd_ms", "metric", "reference", "gain", "lo", "hi"]).to_csv(
        RESULTS / "latency_intervals.csv", index=False)
    return means


def figure(means):
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 9.5, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.52), layout="constrained")
    low, high, k = .10, 1.10, .22
    t = np.linspace(low, high, 180)
    r = inverse(k, t)[2]
    chord = np.interp(t, [low, high], r[[0, -1]])
    c = np.sqrt((low*low+low*high+high*high)/3)
    dc = np.interp(c, t, chord-r)
    ax[0].plot(t, (chord-r)*1000, color="#006f68", linewidth=1.8)
    ax[0].scatter([low, c, high], [0, dc*1000, 0], c=["#1c3343", "#d1652a", "#1c3343"],
                  zorder=3)
    ax[0].set(xlabel="Flight duration (s)", ylabel="Apex contrast below chord (ms)",
              title="An interior duration carries the curvature")
    colors = {"constant_endpoints": ("Constant offset, endpoints", "#555555", "s"),
              "affine_endpoints": ("Affine latency, endpoints", "#bf5622", "v"),
              "affine_random": ("Affine latency, random", "#687caf", "D"),
              "affine_three": ("Affine latency, three durations", "#006f68", "o")}
    for key, (label, color, marker) in colors.items():
        series = means.xs(("affine", key), level=("regime", "policy"))
        ax[1].plot(series.index, series.low_mae_ms, marker=marker, label=label, color=color)
    ax[1].set(xscale="log", yscale="log", xlabel="Apex timestamp jitter, SD (ms)",
              ylabel="Next-flight MAE (ms)", title="Quarter-drag transfer with affine latency")
    ax[1].legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.savefig(ROOT / "figures" / "latency.pdf")
    plt.close(fig)


def recording_figure():
    flight = pd.read_csv(RESULTS / "heck_flights_w4.csv")
    real = json.loads((RESULTS/"heck_recording.json").read_text(encoding="utf-8"))["results"][0]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.42), layout="constrained")
    t = np.linspace(.19, .57, 100)
    r = inverse(real["constant_drag"], t)[2]*1000 + real["offset_ms"]
    ax[0].scatter(flight.duration, flight.contrast*1000, color="#1c3343", s=15, label="Measured events")
    ax[0].plot(t, r, color="#006f68", label="Fit to event times")
    ax[0].axhline(0, color=".7", linewidth=.6)
    ax[0].set(xlabel="Flight duration (s)", ylabel="Apex lead over midpoint (ms)",
              title="High-speed table-tennis recording")
    ax[0].legend(frameon=False, fontsize=7)
    for column, color, label, marker in (("zero_mae_mm", "#555555", "No drag", "s"),
                                         ("timing_mae_mm", "#006f68", "Drag from event times", "o")):
        ax[1].plot(flight.duration, flight[column], color=color, marker=marker,
                   label=label, markersize=4)
    ax[1].set(xlabel="Held-out flight duration (s)", ylabel="Interior height MAE (mm)",
              title="Prediction using the held-out impacts")
    ax[1].legend(frameon=False, fontsize=7)
    fig.savefig(ROOT / "figures" / "recording.pdf")
    plt.close(fig)


if __name__ == "__main__":
    n = summarize(pd.read_csv(RESULTS / "latency_trials.csv"),
                  pd.read_csv(RESULTS / "latency_bounds.csv"))
    figure(n)
    recording_figure()
