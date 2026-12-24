from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
from itertools import product
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from study import DRAGS, LAWS, acquisition, fit_from_impacts, predict_flight
from timing import design, fit_drag, np


def weighted_order(durations, variances, budget):
    """Select a seed pair and then increase the weak-drag Fisher information."""
    predictor = durations**3
    weights = 1/variances
    surface = (predictor[:, None]-predictor[None, :])**2/(variances[:, None]+variances[None, :])
    selected = list(np.unravel_index(np.argmax(surface), surface.shape))
    available = np.ones(len(durations), dtype=bool)
    available[selected] = False
    for _ in range(2, budget):
        total = weights[selected].sum()
        existing_mean = weights[selected] @ predictor[selected] / total
        increase = weights * total/(weights + total) * (predictor-existing_mean)**2
        choice = np.argmax(np.where(available, increase, -np.inf))
        available[choice] = False
        selected.append(choice)
    return np.array(selected)


def trial(case):
    seed, k, law, regime = case
    rng = np.random.default_rng(seed)
    training, times, contrast, _, _, _, test, _ = acquisition(rng, k, law, 1.0, "matched")
    variances = np.full(times.shape, 1e-6+0.00025**2/2)
    if regime == "noisier_short":
        extra_sd = np.minimum(.006, .000035/times**2)
        contrast += rng.normal(0, extra_sd)
        variances += extra_sd**2
    weighted = weighted_order(times, variances, budget=32)
    factor, previous, actual, _ = test["low"]
    result = []
    for size, policy in product((2, 4, 8, 16, 32), ("spread", "random", "weighted")):
        idx = weighted[:size] if policy == "weighted" else design(times, size, policy, rng)
        chosen_variance = variances[idx] if policy == "weighted" else None
        kfit, _ = fit_drag(times[idx], contrast[idx], variances=chosen_variance)
        predictions, _ = predict_flight(kfit*factor, fit_from_impacts(kfit, training), previous)
        result.append((seed, k, law, regime, size, policy, kfit, 1000*np.mean(abs(predictions-actual))))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    cases = list(product(range(38100, 38180), DRAGS, LAWS, ("uniform", "noisier_short")))
    with (ROOT / "results" / "budget.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("seed", "k", "law", "regime", "budget", "policy", "khat", "low_time_mae_ms"))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, rows in enumerate(pool.map(trial, cases, chunksize=4), 1):
                writer.writerows(rows)
                if i % 320 == 0:
                    print(f"{i}/{len(cases)} acquisition-budget cohorts", flush=True)
