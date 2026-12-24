import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from latency import SLOPE_CAP, affine_interval, affine_latency_fit, duration_design, latency_pattern
from study import DRAGS, LAWS, acquisition, fit_from_impacts, predict_flight
from timing import design, feasible_drag, fit_drag, inverse, np


FRAME_RATES = (60, 120, 240, 500, 1000)
IMPACT_BOUND = 0.0005


def evaluate(params):
    seed, k, law, regime = params
    rng = np.random.default_rng(seed)
    train, _, _, offset, _, _, targets, duration = acquisition(rng, k, law, 1.0, "matched")
    start = rng.uniform(0, 30, len(duration))
    error_at_start, error_at_end = rng.uniform(-IMPACT_BOUND, IMPACT_BOUND, (2, len(duration)))
    measured_duration = duration+error_at_end-error_at_start
    midpoint = start+duration/2
    physical_lead = inverse(k, duration)[2]
    latency, _ = latency_pattern(rng, duration, regime)
    apex_clock = midpoint-physical_lead-offset-latency
    factor, previous, target, _ = targets["low"]
    if regime == "constant":
        fit = fit_drag
        indices = {"longest": design(measured_duration, 8, "longest", rng),
                   "random": design(measured_duration, 8, "random", rng),
                   "designed": design(measured_duration, 8, "spread", rng)}

        def interval(t, y, frame_bound):
            return feasible_drag(t, y, IMPACT_BOUND, frame_bound)
    else:
        fit = affine_latency_fit
        indices = {"endpoints": design(measured_duration, 12, "spread", rng),
                   "random": design(measured_duration, 12, "random", rng),
                   "designed": duration_design(measured_duration)}

        def interval(t, y, frame_bound):
            return affine_interval(t, y, frame_bound+(1+2*SLOPE_CAP)*IMPACT_BOUND)

    result = []
    for fps in FRAME_RATES:
        measured = midpoint+(error_at_start+error_at_end)/2-np.round(fps*apex_clock)/fps
        for name, chosen in indices.items():
            t, y = measured_duration[chosen], measured[chosen]
            khat = fit(t, y)[0]
            lo, hi = interval(t, y, 0.5/fps)
            model = fit_from_impacts(khat, train)
            predicted, _ = predict_flight(factor*khat, model, previous)
            result.append((seed, k, law, regime, fps, name, khat, lo, hi, hi-lo, lo <= k <= hi,
                           lo > 0, 1000*np.mean(np.abs(predicted-target))))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    cases = list(product(range(53800, 53848), DRAGS, LAWS, ("constant", "affine")))
    with (ROOT / "results" / "frame_sampling.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("seed", "k", "law", "latency", "fps", "policy", "estimated_k", "lo", "hi",
                         "width", "covers", "excludes_zero", "quarter_mae_ms"))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for number, rows in enumerate(pool.map(evaluate, cases, chunksize=4), 1):
                writer.writerows(rows)
                if number % 192 == 0:
                    print(f"Frame-sampling cohorts {number}/{len(cases)}", flush=True)
