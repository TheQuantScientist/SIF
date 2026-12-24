import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from latency import affine_latency_fit, duration_design, latency_pattern
from study import DRAGS, LAWS, acquisition, fit_from_impacts, predict_flight
from timing import collision_law, design, evaluate_collision, fit_drag, flight, inverse, np


REGIMES = ("constant", "affine")
FACTORS = (0.0, 0.25, 0.5, 1.0, 1.65, 2.0)
HORIZONS = (1, 3, 6)


def passive_fit(train, validation, kind):
    def restitution(k, data):
        if kind == "spline":
            return fit_from_impacts(k, data)
        u, w, _ = inverse(k, data)
        incoming = w[:, :-1]
        coefficient = np.clip(np.sum(incoming*u[:, 1:])/np.sum(incoming**2), 0, 1)
        return np.array([0.0, 10.0]), np.repeat(coefficient, 2)

    def error(k):
        model = restitution(k, train)
        predicted, _ = predict_flight(k, model, validation[:, :-1])
        return float(np.mean((predicted-validation[:, 1:])**2))

    grid = np.linspace(0, 0.6, 61)
    j = np.argmin([error(k) for k in grid])
    low, high = grid[max(0, j-1)], grid[min(len(grid)-1, j+1)]
    for _ in range(12):
        left, right = low+(high-low)/3, high-(high-low)/3
        if error(left) <= error(right):
            high = right
        else:
            low = left
    k = min((grid[j], (low+high)/2), key=error)
    return k, restitution(k, np.concatenate([train, validation]))


def rollout(k, first_landing, bounce):
    intervals, heights = [], []
    w = first_landing
    for _ in range(max(HORIZONS)):
        duration, w, _, height = flight(k, bounce(w)*w)
        intervals.append(duration)
        heights.append(height)
    return np.asarray(intervals), np.asarray(heights)


def evaluate(params):
    seed, k, law, regime = params
    rng = np.random.default_rng(seed)
    training, times, contrasts, _, speed, truth, _, true_duration = acquisition(
        rng, k, law, 1.0, "matched")
    delays, _ = latency_pattern(rng, true_duration, regime)
    augmented = contrasts+delays
    picks = (design(times, 8, "spread", rng) if regime == "constant" else duration_design(times))
    if regime == "constant":
        calibrated, _ = fit_drag(times[picks], augmented[picks])
    else:
        calibrated, _ = affine_latency_fit(times[picks], augmented[picks])
    order = rng.permutation(len(training))
    models = {"zero_drag": (0.0, fit_from_impacts(0.0, training)),
              "passive_constant": passive_fit(training[order[:48]], training[order[48:]], "constant"),
              "passive_spline": passive_fit(training[order[:48]], training[order[48:]], "spline"),
              "apex": (calibrated, fit_from_impacts(calibrated, training)),
              "known_drag": (k, fit_from_impacts(k, training))}
    launch = rng.uniform(1.1, 4.6, 256)
    initial_error = rng.normal(0, np.sqrt(2)*0.00025, len(launch))
    results = []
    for factor in FACTORS:
        first_time, landing, _, _ = flight(factor*k, launch)
        actual_t, actual_h = rollout(factor*k, landing, lambda w: collision_law(law, w))
        measured = first_time+initial_error
        for policy, (est_k, model) in models.items():
            _, estimated_landing, _ = inverse(factor*est_k, measured)
            out_t, out_h = rollout(factor*est_k, estimated_landing, lambda w: evaluate_collision(model, w))
            restitution = np.mean(np.abs(evaluate_collision(model, speed)-truth))
            for n in HORIZONS:
                results.append((seed, k, law, regime, factor, policy, n, est_k, restitution,
                                1000*np.mean(np.abs((out_t[:n]-actual_t[:n]).sum(axis=0))),
                                1000*np.mean(np.abs(out_t[n-1]-actual_t[n-1])),
                                1000*np.mean(np.abs(out_h[n-1]-actual_h[n-1]))))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    cases = list(product(range(50900, 50964), DRAGS, LAWS, REGIMES))
    path = ROOT / "results" / "transfer.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("seed", "k", "law", "latency", "factor", "policy", "horizon", "estimated_k",
                         "restitution_mae", "arrival_mae_ms", "duration_mae_ms", "height_mae_mm"))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for number, rows in enumerate(pool.map(evaluate, cases, chunksize=4), 1):
                writer.writerows(rows)
                if number % 192 == 0:
                    print(f"Transfer cohorts {number}/{len(cases)}", flush=True)
