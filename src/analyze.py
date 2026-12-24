import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "results" / ".matplotlib"))

from timing import inverse, np

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULTS = ROOT / "results"
COLORS = {"impact_only": "#474747", "longest": "#bd560d", "random": "#6378ae",
          "spread": "#00746f", "full": "#7c4584", "known_drag": "#758234"}


def summarize(trials, bounds):
    fields = ["low_time_mae_ms", "high_time_mae_ms", "same_time_mae_ms", "collision_mae",
              "low_height_mae_mm", "drag_error"]
    groups = ["regime", "jitter_ms", "policy"]
    means = trials.groupby(groups)[fields].mean()
    medians = trials.groupby(groups)[fields].median().add_suffix("_median")
    means.join(medians).to_csv(RESULTS / "cohort_summary.csv")
    cols = ["regime", "apex_ms", "policy"]
    bounds.assign(feasible=bounds.lo.notna()).groupby(cols).agg(
        n=("seed", "size"), coverage=("covers", "mean"), feasible=("feasible", "mean"),
        median_width=("width", "median"), mean_width=("width", "mean")
    ).to_csv(RESULTS / "bounds_summary.csv")

    rng = np.random.default_rng(729)
    intervals = []
    for (regime, jitter), group in trials.groupby(["regime", "jitter_ms"]):
        for metric in ("low_time_mae_ms", "same_time_mae_ms", "high_time_mae_ms", "collision_mae"):
            paired = group.groupby(["seed", "policy"])[metric].mean().unstack()
            replay = rng.integers(0, len(paired), (20000, len(paired)))
            for other in ("impact_only", "longest", "random"):
                gains = (paired[other] - paired.spread).to_numpy()
                lo, hi = np.quantile(gains[replay].mean(axis=1), [0.025, 0.975])
                intervals.append(dict(regime=regime, jitter_ms=jitter, metric=metric, reference=other,
                                      block_mean_gain=gains.mean(), ci_low=lo, ci_high=hi))
    pd.DataFrame(intervals).to_csv(RESULTS/"intervals.csv", index=False)
    summary = {"cohorts": int(len(trials)//8), "row_count": len(trials),
               "bounded_trials": int(len(bounds)//4), "seed_blocks": trials.seed.nunique()}
    (RESULTS/"counts.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def summarize_budget():
    budget = pd.read_csv(RESULTS / "budget.csv")
    groups = ["regime", "budget", "policy"]
    budget.groupby(groups).low_time_mae_ms.agg(["size", "mean", "median"]).to_csv(
        RESULTS / "budget_summary.csv")
    rng = np.random.default_rng(3300)
    rows = []
    for (regime, size), group in budget.groupby(["regime", "budget"]):
        paired = group.groupby(["seed", "policy"]).low_time_mae_ms.mean().unstack()
        replay = rng.integers(0, len(paired), (20000, len(paired)))
        for a, b in (("random", "spread"), ("spread", "weighted")):
            gain = (paired[a]-paired[b]).to_numpy()
            lo, hi = np.quantile(gain[replay].mean(axis=1), [0.025, 0.975])
            rows.append((regime, size, a, b, gain.mean(), lo, hi))
    pd.DataFrame(rows, columns=["regime", "budget", "baseline", "design", "gain_ms", "lo", "hi"]).to_csv(
        RESULTS / "budget_intervals.csv", index=False)


def figures(trials, bounds):
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 9, "pdf.fonttype": 42})
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    eq = pd.read_csv(RESULTS/"equivalence.csv")
    fig, panels = plt.subplots(1, 2, figsize=(7.0, 2.50), layout="constrained")
    panels[0].plot(eq.alternate_speed, np.full(len(eq), 0.81), label="True contact, drag present",
                   color=COLORS["spread"])
    panels[0].plot(eq.alternate_speed, eq.alternate_ratio, label="Timing-equivalent contact, no drag",
                   color=COLORS["impact_only"], linestyle="--")
    panels[0].set(xlabel="Incoming speed on the no-drag scale (m/s)", ylabel="Restitution",
                  ylim=(.67, .825), title="Two contact laws fit the same impact times")
    panels[0].legend(frameon=False, loc="lower left", fontsize=7)
    for k in (0.03, 0.10, 0.22):
        ts = np.linspace(.07, 1.04, 200)
        panels[1].plot(ts, 1000*inverse(k, ts)[2], label=f"{k:.2f} m$^{{-1}}$")
    panels[1].set(xlabel="Inter-impact time (s)", ylabel="Apex lead over midpoint (ms)",
                  title="Timing signal grows with flight duration")
    panels[1].legend(frameon=False, title="Drag", fontsize=7)
    fig.savefig(out/"identifiability.pdf")
    plt.close(fig)

    fig, panels = plt.subplots(1, 2, figsize=(7.0, 2.75), layout="constrained")
    matched = trials[trials.regime == "matched"].groupby(["jitter_ms", "policy"]).mean(numeric_only=True)
    styles = {"impact_only": ("Impact only", "s"), "longest": ("Eight longest", "v"),
              "random": ("Eight random", "D"), "spread": ("Four short + four long", "o"),
              "full": ("All 80 apices", "P"), "known_drag": ("Known drag", "X")}
    for name, (label, marker) in styles.items():
        data = matched.xs(name, level="policy")
        panels[0].plot(data.index, data.low_time_mae_ms, marker=marker, label=label,
                       color=COLORS[name], markersize=4)
    panels[0].set(xscale="log", yscale="log", xlabel="Apex timestamp jitter, SD (ms)",
                  ylabel="Next-flight MAE (ms)", title="Test at one quarter of training drag")
    panels[0].legend(frameon=False, fontsize=7, loc="lower right")
    widths = bounds[bounds.regime == "constant_offset"].groupby(["apex_ms", "policy"]).width.median()
    for name in ("longest", "random", "spread"):
        data = widths.xs(name, level="policy")
        label, marker = styles[name]
        panels[1].plot(data.index, data, marker=marker, label=label,
                       color=COLORS[name], markersize=4)
    panels[1].set(xscale="log", xlabel="Apex timestamp error bound (ms)",
                  ylabel="Median drag interval width (m$^{-1}$)", title="Feasible sets under bounded errors")
    panels[1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.savefig(out/"experiments.pdf")
    plt.close(fig)


if __name__ == "__main__":
    trials = pd.read_csv(RESULTS/"trials.csv")
    trials["drag_error"] = (trials.khat-trials.k).abs()
    bounds = pd.read_csv(RESULTS/"bounds.csv")
    summarize(trials, bounds)
    summarize_budget()
    figures(trials, bounds)
