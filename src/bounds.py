from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from timing import design, feasible_drag, flight, inverse, np


def bounded_trial(params):
    seed, k, apex_ms, regime = params
    rng = np.random.default_rng(seed)
    speeds = rng.uniform(0.42, 6.0, 80)
    flight_length, _, ascent, _ = flight(k, speeds)
    apex_bound = apex_ms/1000
    impact_bound = 0.0005
    e0, e1 = rng.uniform(-impact_bound, impact_bound, (2, len(speeds)))
    apex_error = rng.uniform(-apex_bound, apex_bound, len(speeds))
    offset = rng.uniform(-0.025, 0.025)
    if regime == "variable_offset":
        offset += (speeds/6.0 - 0.5) * 0.016
    contrast = flight_length/2 - ascent + (e0+e1)/2 - apex_error + offset
    times = flight_length + e1-e0
    output = []
    for rule in ("shortest", "longest", "random", "spread"):
        idx = design(times, 8, rule, rng)
        lo, hi = feasible_drag(times[idx], contrast[idx], impact_bound, apex_bound)
        output.append((seed, k, apex_ms, regime, rule, lo, hi, hi-lo, lo <= k <= hi))
    return output


def independent_checks():
    from scipy.integrate import solve_ivp

    err = []
    for k, speed in product((0.0, 1e-6, 0.03, 0.10, 0.22, 0.60),
                              np.geomspace(0.15, 9.0, 12)):
        def rhs(_, state):
            v = state[1]
            return [v, -9.81 - k*v*abs(v)]

        def landing(_, state):
            return state[0]

        def apex(_, state):
            return state[1]

        landing.terminal, landing.direction = True, -1
        apex.direction = -1
        sol = solve_ivp(rhs, [0, 6], [0, speed], events=(landing, apex), method="DOP853",
                        rtol=5e-13, atol=1e-14, max_step=0.025)
        duration, v_land, ascend, height = flight(k, speed)
        uinv, vinv, contrast = inverse(k, duration)
        err.append([k, speed, sol.t_events[0][0]-duration, -sol.y_events[0][0, 1]-v_land,
                    sol.t_events[1][0]-ascend, sol.y_events[1][0, 0]-height, uinv-speed,
                    vinv-v_land, contrast-(duration/2-ascend)])
    np.savetxt(ROOT/"results"/"numerical_checks.csv", err, delimiter=",", comments="",
               header="k,launch,time_error,landing_error,apex_time_error,height_error,inverse_launch_error,inverse_landing_error,contrast_error")
    print("DOP853 and inverse max abs errors", np.max(np.abs(np.array(err)[:, 2:]), axis=0))


if __name__ == "__main__":
    independent_checks()
    agenda = list(product(range(29100, 29260), (0.03, 0.10, 0.22), (0.5, 2.0, 6.0),
                          ("constant_offset", "variable_offset")))
    with (ROOT / "results" / "bounds.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("seed", "k", "apex_ms", "regime", "policy", "lo", "hi", "width", "covers"))
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
            for index, rows in enumerate(pool.map(bounded_trial, agenda, chunksize=5), start=1):
                writer.writerows(rows)
                if index % 480 == 0:
                    print(f"{index}/{len(agenda)} bounded timing trials", flush=True)
