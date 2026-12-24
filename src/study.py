import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
from itertools import product
import os
from pathlib import Path
from time import perf_counter


from timing import (G, collision_law, design, evaluate_collision, fit_collision, fit_drag,
                    flight, inverse, np)


LAWS = ("constant", "decreasing", "increasing", "curved")
DRAGS = (0.03, 0.10, 0.22)
NOISE_MS = (0.25, 1.0, 3.0, 8.0)
POLICIES = ("impact_only", "one_synchronized", "shortest", "longest", "random", "spread",
            "full", "known_drag")


@lru_cache(maxsize=20)
def mixed_table(quadratic, linear, step=0.0005):
    """Independent RK4 integration of speed and displacement, outward from apex."""
    speeds = np.zeros(2)
    heights = np.zeros(2)
    clock = 0.0
    phases = np.array([1, -1])
    records = [[(0.0, 0.0, 0.0)] for _ in phases]

    def acceleration(v):
        return G + phases * (linear*v + quadratic*v*v)

    while heights[1] < 6.0:
        first = acceleration(speeds)
        second = acceleration(speeds + step*first/2)
        third = acceleration(speeds + step*second/2)
        fourth = acceleration(speeds + step*third)
        heights += step * (speeds + step * (first + second + third) / 6)
        speeds += step * (first + 2*second + 2*third + fourth) / 6
        clock += step
        if records[0][-1][1] < 10:
            records[0].append((clock, speeds[0], heights[0]))
        else:
            speeds[0] = 0
        records[1].append((clock, speeds[1], heights[1]))
    up, down = [np.array(rec).T for rec in records]
    return up, down


def simulate(k, speeds, linear=0):
    if linear == 0:
        return flight(k, speeds)
    up, down = mixed_table(k, linear)
    ascent = np.interp(speeds, up[1], up[0])
    apex = np.interp(speeds, up[1], up[2])
    descent = np.interp(apex, down[2], down[0])
    land = np.interp(apex, down[2], down[1])
    return ascent + descent, land, ascent, apex


def acquisition(rng, k, law, noise_ms, regime):
    linear = 0.24 if regime == "mixed_drag" else 0
    dwell = 0.006 if regime == "contact_dwell" else 0
    sigma = noise_ms / 1000
    impact_sigma = min(sigma / 4, 0.0006)
    offset = rng.uniform(-0.024, 0.024)
    launches = np.zeros((64, 7))
    launches[:, 0] = rng.uniform(1.5, 6.1, len(launches))
    times = np.zeros_like(launches)
    for index in range(launches.shape[1]):
        t, incoming, _, _ = simulate(k, launches[:, index], linear)
        times[:, index] = t + dwell * (0.75 + 0.1 * launches[:, index])
        if index + 1 < launches.shape[1]:
            launches[:, index + 1] = incoming * collision_law(law, incoming)
    stamps = np.c_[np.zeros(len(times)), np.cumsum(times, axis=1)]
    stamps += rng.normal(0, impact_sigma, stamps.shape)
    train = np.diff(stamps, axis=1)

    candidates = rng.uniform(0.42, 6.0, 80)
    time, _, ascent, _ = simulate(k, candidates, linear)
    start_error, end_error = rng.normal(0, impact_sigma, (2, len(candidates)))
    dwell_time = dwell * (0.75 + 0.1 * candidates)
    durations = time + dwell_time + end_error - start_error
    contrast = (time - dwell_time + end_error + start_error)/2 - ascent + offset
    contrast += rng.normal(0, sigma, len(candidates))

    # The test velocity distribution is fixed rather than selected by training support.
    test_speed = np.linspace(0.55, 4.1, 401)
    truth = collision_law(law, test_speed)
    target = {}
    for label, factor in (("same", 1.0), ("low", 0.25), ("high", 1.65)):
        first = rng.uniform(1.1, 4.6, 256)
        first_t, first_land, _, _ = simulate(k*factor, first, linear*factor)
        next_launch = first_land * collision_law(law, first_land)
        next_t, _, _, next_h = simulate(k*factor, next_launch, linear*factor)
        target[label] = (factor, first_t + dwell * (0.75 + 0.1*first),
                         next_t + dwell * (0.75 + 0.1*next_launch), next_h)
    return train, durations, contrast, offset, test_speed, truth, target, time


def fit_from_impacts(k, training):
    u, w, _ = inverse(k, np.maximum(training, 1e-4))
    incoming = w[:, :-1].ravel()
    return fit_collision(incoming, u[:, 1:].ravel() / incoming)


def predict_flight(k, model, previous):
    _, incoming, _ = inverse(k, previous)
    launch = incoming * evaluate_collision(model, incoming)
    duration, _, _, height = flight(k, launch)
    return duration, height


def experiment(task):
    seed, law, k, noise_ms, regime = task
    rng = np.random.default_rng(seed)
    train, durations, contrast, offset, test_speed, truth, target, _ = acquisition(
        rng, k, law, noise_ms, regime)
    out = []
    for policy in POLICIES:
        clock = np.nan
        if policy == "impact_only":
            khat = 0.0
        elif policy == "known_drag":
            khat = k
        else:
            selected = design(durations, 8, policy, rng)
            khat, clock = fit_drag(durations[selected], contrast[selected],
                                   sync=policy == "one_synchronized")
        model = fit_from_impacts(khat, train)
        learned = evaluate_collision(model, test_speed)
        row = {"seed": seed, "law": law, "k": k, "jitter_ms": noise_ms, "regime": regime,
               "policy": policy, "khat": khat, "offset_error_ms": 1000*(clock - offset),
               "collision_mae": float(np.mean(np.abs(truth-learned)))}
        for label, (factor, prev, next_t, next_h) in target.items():
            predicted, height = predict_flight(khat*factor, model, prev)
            row[label+"_time_mae_ms"] = 1000*np.mean(np.abs(predicted - next_t))
            row[label+"_height_mae_mm"] = 1000*np.mean(np.abs(height - next_h))
        out.append(row)
    return out


def equivalence():
    """Exact conjugacy on a continuum of observed durations under true drag."""
    true_drag, other_drag = 0.20, 0.0
    durations = np.linspace(0.12, 0.91, 501)
    _, land, _ = inverse(true_drag, durations)
    next_duration = flight(true_drag, 0.81*land)[0]
    other_launch, _, _ = inverse(other_drag, next_duration)
    _, other_land, _ = inverse(other_drag, durations)
    other_ratio = other_launch / other_land
    identified_next = flight(true_drag/4, 0.81*inverse(true_drag/4, durations)[1])[0]
    # With k'=0, the same learned contact law applies after any density multiplier.
    misidentified_next = flight(0, other_ratio*other_land)[0]
    return np.c_[durations, next_duration, other_land, other_ratio, identified_next,
                 misidentified_next]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("results/trials.csv"))
    args = parser.parse_args()
    tasks = [(*case, "matched") for case in product(range(16700, 16700+args.seeds), LAWS,
                                                    DRAGS, NOISE_MS)]
    tasks += [(*case, regime) for regime, drags in (("weak_drag", (0.0, 0.01)),
                                                    ("mixed_drag", DRAGS),
                                                    ("contact_dwell", DRAGS))
              for case in product(range(16700, 16700+args.seeds), LAWS, drags, (1.0, 3.0))]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    print(f"Running {len(tasks)} cohorts on {args.workers} worker processes", flush=True)
    start = perf_counter()
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = None
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for index, rows in enumerate(pool.map(experiment, tasks, chunksize=4), start=1):
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                if index % 160 == 0 or index == len(tasks):
                    handle.flush()
                    print(f"{index}/{len(tasks)} cohorts in {perf_counter()-start:.1f} s", flush=True)
    np.savetxt(args.output.with_name("equivalence.csv"), equivalence(), delimiter=",",
               header="duration,next_duration,alternate_speed,alternate_ratio,low_drag_next,alternate_next",
               comments="")


if __name__ == "__main__":
    main()
