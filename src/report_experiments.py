import argparse
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]

from timing import inverse, np
import pandas as pd


RESULTS = ROOT / "results"

PREAMBLE = r"""
\usepackage{tikz}
\usetikzlibrary{plotmarks}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\definecolor{plotTeal}{HTML}{006D68}
\definecolor{plotBlue}{HTML}{3F5D95}
\definecolor{plotOrange}{HTML}{B35321}
\definecolor{plotPurple}{HTML}{73407F}
\definecolor{plotOlive}{HTML}{667330}
\definecolor{plotGray}{HTML}{46484D}
\pgfplotsset{
  paper panel/.style={
    width=\linewidth,height=.69\linewidth,
    axis x line*=bottom,axis y line*=left,
    axis line style={black!65,line width=.45pt},
    tick align=outside,tick style={black!65,line width=.4pt},
    tick label style={font=\scriptsize},label style={font=\footnotesize},
    log ticks with fixed point,
    title style={font=\footnotesize\bfseries},
    ymajorgrids,major grid style={black!13,line width=.35pt},
    legend columns=2,
    legend style={at={(.5,0)},anchor=north,yshift=-32pt,
      font=\scriptsize,draw=none,fill=none,cells={anchor=west},inner sep=2pt},
    every axis plot/.append style={line width=.9pt,mark size=1.65pt},
  }
}
""".strip()

STYLES = {
    "impact_only": "plotGray,densely dashed,mark=square*",
    "zero_drag": "plotGray,densely dashed,mark=square*",
    "longest": "plotOrange,mark=triangle*",
    "random": "plotBlue,dashed,mark=diamond*",
    "spread": "plotTeal,mark=*",
    "weighted": "plotPurple,densely dashed,mark=triangle*",
    "full": "plotOlive,densely dotted,mark=pentagon*",
    "known_drag": "black!60,loosely dotted,mark=x",
    "affine_three": "plotTeal,mark=*",
    "affine_random": "plotBlue,dashed,mark=diamond*",
    "affine_endpoints": "plotOrange,mark=triangle*",
    "constant_endpoints": "plotGray,densely dashed,mark=square*",
    "apex": "plotTeal,mark=*",
    "passive_constant": "plotOrange,dashdotted,mark=triangle*",
    "passive_spline": "plotBlue,dashed,mark=diamond*",
    "designed": "plotTeal,mark=*",
    "endpoints": "plotOrange,mark=triangle*",
}


def load(filename):
    return pd.read_csv(RESULTS / filename)


def bootstrap(gains, rng):
    values = gains.to_numpy()
    sample = rng.integers(0, len(values), size=(20000, len(values)))
    lo, hi = np.quantile(values[sample].mean(axis=1), [.025, .975])
    return (len(values), float(values.mean()), float(lo), float(hi))


def followup_tables():
    transfer = load("transfer.csv")
    transfer["drag_error"] = np.abs(transfer["estimated_k"]-transfer["k"])
    cols = ["arrival_mae_ms", "duration_mae_ms", "height_mae_mm", "restitution_mae", "drag_error"]
    transfer.groupby(["latency", "law", "factor", "horizon", "policy"])[cols].mean().to_csv(
        RESULTS / "transfer_summary.csv")
    transfer["law_group"] = transfer.law.where(transfer.law=="constant", "speed-dependent")
    rows = []
    rng = np.random.default_rng(50964)
    for (law, rho, horizon), group in transfer.groupby(["law_group", "factor", "horizon"]):
        paired = group.groupby(["seed", "policy"]).arrival_mae_ms.mean().unstack()
        for ref in ("zero_drag", "passive_constant", "passive_spline", "known_drag"):
            stats = bootstrap(paired[ref]-paired.apex, rng)
            rows.append((law, rho, horizon, ref, *stats))
    pd.DataFrame(rows, columns=["law_group", "factor", "horizon", "reference", "n_blocks",
                                "gain_ms", "ci_low", "ci_high"]).to_csv(
        RESULTS / "transfer_intervals.csv", index=False)

    frames = load("frame_sampling.csv")
    frames["drag_error"] = np.abs(frames["estimated_k"]-frames["k"])
    by = ["latency", "fps", "policy"]
    frames.groupby(by).agg(trials=("seed", "size"), coverage=("covers", "mean"),
                           excludes_zero=("excludes_zero", "mean"), width_median=("width", "median"),
                           quarter_mae_ms=("quarter_mae_ms", "mean"), drag_error=("drag_error", "mean")).to_csv(
                               RESULTS / "frame_sampling_summary.csv")
    rows = []
    rng = np.random.default_rng(53848)
    for (latency, fps), group in frames.groupby(["latency", "fps"]):
        paired = group.groupby(["seed", "policy"]).quarter_mae_ms.mean().unstack()
        for ref in (("random", "longest") if latency=="constant" else ("random", "endpoints")):
            rows.append((latency, fps, ref, *bootstrap(paired[ref]-paired.designed, rng)))
    pd.DataFrame(rows, columns=["latency", "fps", "reference", "n_blocks", "gain_ms",
                                "ci_low", "ci_high"]).to_csv(RESULTS / "frame_sampling_intervals.csv",
                                                           index=False)
    return transfer, frames


def plot(x, y, style, name=None):
    coords = [f"({a:.6g},{b:.6g})" for a, b in zip(x, y, strict=True)]
    points = "\n".join("  "+" ".join(coords[i:i+6]) for i in range(0, len(coords), 6))
    series = rf"\addplot[{style}] coordinates {{"+"\n"+points+"\n};"
    if name is not None:
        series += "\n"+rf"\addlegendentry{{{name}}}"
    return series


def panel(title, xlabel, ylabel, series, options=""):
    config = f"paper panel,title={{{title}}},xlabel={{{xlabel}}},ylabel={{{ylabel}}}"
    if options:
        config += ","+options
    return "\n".join([
        r"\begin{minipage}[t]{.485\linewidth}", r"\centering",
        r"\begin{tikzpicture}[baseline=(current bounding box.north)]",
        f"\\begin{{axis}}[{config}]",
        *series, r"\end{axis}", r"\end{tikzpicture}", r"\end{minipage}",
    ])


def panels(*parts):
    rows = [parts[i]+"\n\\hfill\n"+parts[i+1] for i in range(0, len(parts), 2)]
    return "\n\\par\\smallskip\n".join(rows)


def grouped_plot(data, key, x, y, names, scale=1):
    return [plot(data[data[key]==name].sort_values(x)[x],
                 scale*data[data[key]==name].sort_values(x)[y], STYLES[name], label)
            for name, label in names]


def identifiability():
    eq = load("equivalence.csv").iloc[::10]
    left = panel("(a) Equivalent restitution laws", "Incoming speed (m/s)", "Restitution",
                 [plot(eq.alternate_speed, np.full(len(eq), .81), "plotTeal,mark=none", "Constant law"),
                  plot(eq.alternate_speed, eq.alternate_ratio, "plotGray,dashed,mark=none", "Zero drag")],
                 "xmin=.5,xmax=4.55,ymin=.68,ymax=.84")
    t = np.linspace(.07, 1.04, 41)
    right = panel("(b) Lead carries flight information", "Flight duration (s)", "Apex lead (ms)",
                  [plot(t, 1000*inverse(k,t)[2], style, rf"\({k:.2f}\invmetre\)")
                   for k, style in ((.03,"plotBlue,dashed"),(.10,"plotOrange,dashdotted"),(.22,"plotTeal"))],
                  "xmin=0,xmax=1.1,ymin=0")
    return panels(left, right)


def offset_results():
    matched = load("cohort_summary.csv").query("regime == 'matched'")
    interval = load("bounds_summary.csv").query("regime == 'constant_offset'")
    budgets = load("budget_summary.csv")
    chosen = (("longest","Longest"), ("random","Random"), ("spread","Balanced"))
    all_scores = (("impact_only","Impact only"), *chosen, ("full","Full pool"), ("known_drag","Known drag"))
    left = panel("(a) Transfer across jitter levels", "Apex jitter SD (ms)", "Next-flight MAE (ms)",
                 grouped_plot(matched, "policy", "jitter_ms", "low_time_mae_ms", all_scores),
                 "ymode=log,xmode=log,xtick={.25,1,3,8},xticklabels={0.25,1,3,8}")
    right = panel("(b) Bounded errors", "Apex error bound (ms)", r"Median interval width (\(\mathrm{m}^{-1}\))",
                  grouped_plot(interval, "policy", "apex_ms", "median_width", chosen),
                  "xmode=log,xtick={.5,2,6},xticklabels={0.5,2,6},ymin=0")
    budget_names = (("random","Random"),("spread","Balanced"),("weighted","Variance-weighted"))
    budget_panels = [panel(title, "Acquired apices", "Next-flight MAE (ms)",
                           grouped_plot(budgets[budgets.regime==regime], "policy","budget","mean",budget_names),
                           "xmode=log,ymode=log,xtick={2,4,8,16,32},xticklabels={2,4,8,16,32}")
                     for regime, title in (("uniform","(c) Constant timing variance"),
                                           ("noisier_short","(d) Unequal timing variance"))]
    return panels(left, right, *budget_panels)


def affine_results():
    t = np.linspace(.1, 1.1, 45)
    r = inverse(.22,t)[2]
    chord = np.interp(t, [t[0],t[-1]], r[[0,-1]])
    c = np.sqrt((.1**2+.1*1.1+1.1**2)/3)
    a = panel("(a) Physical chord gap", "Flight duration (s)", "Gap below chord (ms)",
              [plot(t,1000*(chord-r),"plotTeal,mark=none"),
               plot([.1,c,1.1],[0,np.interp(c,t,1000*(chord-r)),0],
                    "only marks,plotOrange,mark=*","Selected durations")],
              "xmin=.05,xmax=1.15,ymin=0")
    frame = load("latency_summary.csv").query("regime == 'affine'")
    names = (("constant_endpoints","Constant offset, endpoints"),("affine_endpoints","Affine, endpoints"),
             ("affine_random","Affine, random"),("affine_three","Affine, three durations"))
    b = panel("(b) Transfer under affine latency", "Apex jitter SD (ms)", "Next-flight MAE (ms)",
              grouped_plot(frame,"policy","apex_sd_ms","low_mae_ms",names),
              "xmode=log,ymode=log,xtick={.25,1,3},xticklabels={0.25,1,3},legend columns=1")
    return panels(a,b)


def recorded():
    real = json.loads((RESULTS/"heck_recording.json").read_text(encoding="utf-8"))["results"][0]
    runs = load("heck_flights_w4.csv").sort_values("duration")
    times = np.linspace(.19,.57,41)
    lead = 1000*inverse(real["constant_drag"],times)[2]+real["offset_ms"]
    left = panel("(a) Apex contrast on recorded flights", "Flight duration (s)", "Apex lead (ms)",
                 [plot(runs.duration,1000*runs.contrast,"only marks,plotGray,mark=*","Measured"),
                  plot(times,lead,"plotTeal,mark=none","Timing fit")])
    right = panel("(b) Held-out interior heights", "Flight duration (s)", "Height MAE (mm)",
                  [plot(runs.duration,runs.zero_mae_mm,STYLES["zero_drag"],"Zero drag"),
                   plot(runs.duration,runs.timing_mae_mm,STYLES["apex"],"Apex calibration"),
                   plot(runs.duration,runs.shape_mae_mm,STYLES["passive_spline"],"Position fit")])
    return panels(left,right)


def recorded_events():
    metadata = json.loads((RESULTS / "heck_recording.json").read_text(encoding="utf-8"))
    window = 4
    flights = load(f"heck_flights_w{window}.csv").sort_values("duration")
    flight = flights.iloc[(len(flights) - 1) // 2]
    first, last = int(flight.first_frame), int(flight.last_frame)
    positions = load("heck_positions.csv").set_index("coach_frame")
    positions = positions.loc[first - window - 1:last + window + 1].copy()

    contacts = []
    for frame in (first, last):
        contacts.extend(range(frame - window - 1, frame - 1))
        contacts.extend(range(frame + 2, frame + window + 2))
    apex_search = positions.loc[first + window + 2:last - window - 2, "intensity_y_px"]
    apex_frame = int(apex_search.idxmin())
    apex_window = slice(apex_frame - window, apex_frame + window)

    positions["elapsed_ms"] = 1000 * (positions.time - flight.left)
    positions["height_mm"] = (positions.loc[first, "intensity_y_px"] -
                              positions.intensity_y_px) * 1000 * metadata["metres_per_px"]
    samples = [
        (positions, "plotGray!55,mark=*", "Measured centroids"),
        (positions.loc[contacts], "plotOrange,mark=square*,mark size=2pt", "Impact fit samples"),
        (positions.loc[apex_window], "plotTeal,mark=diamond*,mark size=2.4pt", "Apex fit samples"),
    ]
    low, high = positions.height_mm.min(), positions.height_mm.max()
    span = high - low
    bottom, top = low - .05 * span, high + .08 * span
    guides = []
    for event, label in ((flight.left, "First impact"), (flight.apex, "Apex"),
                         (flight.right, "Second impact")):
        t = 1000 * (event - flight.left)
        guides.append(rf"\draw[black!55,densely dashed] (axis cs:{t:.6g},{bottom:.6g}) -- "
                      rf"(axis cs:{t:.6g},{top:.6g}) node[above=3pt,font=\scriptsize,text=black] {{{label}}};")
    return "\n".join([
        r"\begin{tikzpicture}",
        r"\begin{axis}[paper panel,height=.45\linewidth,",
        r"  xlabel={Time from first fitted impact (ms)},ylabel={Vertical displacement (mm)},",
        r"  legend columns=3,clip=false,",
        f"  ymin={bottom:.6g},ymax={top:.6g},enlarge x limits=.03]",
        *guides,
        *(plot(rows.elapsed_ms, rows.height_mm, f"only marks,{style}", label)
          for rows, style, label in samples),
        r"\end{axis}",
        r"\end{tikzpicture}",
    ])


def transfer_results(transfer):
    means = transfer.groupby(["factor","horizon","policy"]).arrival_mae_ms.mean().reset_index()
    titles = (("zero_drag","Zero drag"),("passive_constant","Passive constant"),
              ("passive_spline","Passive spline"),("apex","Apex calibration"),("known_drag","Known drag"))
    return panels(*(panel(title,"Test drag multiplier","Cumulative timing MAE (ms)",
                          grouped_plot(means[means.horizon==n],"policy","factor","arrival_mae_ms",titles),
                          "ymode=log,xtick={0,.25,.5,1,1.65,2}")
                    for n,title in ((1,"(a) One predicted flight"),(6,"(b) Six predicted flights"))))


def frame_results(frames):
    groups = frames.groupby(["latency","fps","policy"])[["quarter_mae_ms","excludes_zero"]].mean().reset_index()
    output = []
    for case, title, letters, third in (("constant","Constant offset",("a","b"),"longest"),
                                         ("affine","Affine latency",("c","d"),"endpoints")):
        frame = groups[groups.latency==case]
        names = ((third,third.capitalize()),("random","Random"),("designed","Designed"))
        options = "xmode=log,xtick={60,120,240,500,1000},xticklabels={60,120,240,500,1000}"
        output.append(panel(f"({letters[0]}) {title}", "Camera frame rate (Hz)", "Next-flight MAE (ms)",
                            grouped_plot(frame,"policy","fps","quarter_mae_ms",names),options+",ymode=log"))
        output.append(panel(f"({letters[1]}) {title}", "Camera frame rate (Hz)",
                            r"Intervals excluding zero (\%)",
                            grouped_plot(frame,"policy","fps","excludes_zero",names,scale=100),
                            options+",ymin=0,ymax=105"))
    return panels(*output)


def update_manuscript(body, blocks):
    for label, block in blocks:
        start, end = "% BEGIN INLINE "+label, "% END INLINE "+label
        left, sep, tail = body.partition(start)
        _, sep_end, right = tail.partition(end)
        if not (sep and sep_end):
            raise ValueError(f"Missing inline block {label}")
        body = left+start+"\n"+block+"\n"+end+right
    assert not re.search(r"\\(?:includegraphics|input)\b",body)
    return body


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--embed", action="store_true")
    args = parser.parse_args()
    transfer, frames = followup_tables()
    if args.embed:
        blocks = [
            ("preamble",PREAMBLE),
            ("identifiability",identifiability()),
            ("offset",offset_results()),
            ("affine",affine_results()),
            ("recording",recorded()),
            ("recording events",recorded_events()),
            ("transfer",transfer_results(transfer)),
            ("frames",frame_results(frames)),
        ]
        path = ROOT / "template.tex"
        path.write_text(update_manuscript(path.read_text(encoding="utf-8"),blocks),encoding="utf-8")
