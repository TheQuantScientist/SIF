import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from study import DRAGS, LAWS, acquisition, fit_from_impacts, predict_flight
from timing import G, design, fit_drag, flight, inverse, np


REGIMES = ("constant", "affine", "curved")
SLOPE_CAP = 0.040
CURVE_CAP = 0.005
BUDGET = 12
POLICIES = ("impact_only", "constant_endpoints", "affine_endpoints", "affine_random",
            "affine_three", "known_latency")


def duration_design(lengths, n=BUDGET):
    """Round the weak-drag optimum to unique flights observed in this pool."""
    order = np.argsort(lengths)
    a, b = lengths[order[[0, -1]]]
    c = np.sqrt((a*a + a*b + b*b)/3)
    middle_count = n//2
    lower_count = min(n-middle_count-1, max(1, round(n*(b-c)/(2*(b-a)))))
    upper_count = n-middle_count-lower_count
    available = order[lower_count:-upper_count]
    middle = available[np.argsort(np.abs(lengths[available]-c))[:middle_count]]
    return np.r_[order[:lower_count], middle, order[-upper_count:]]


def affine_latency_fit(lengths, contrasts, hi=0.6):
    centered = lengths-lengths.mean()
    energy = centered @ centered

    def profile(k):
        errors = contrasts - inverse(np.asarray(k)[..., None], lengths)[2]
        mean = errors.mean(axis=-1, keepdims=True)
        slope = (errors @ centered) / energy
        residuals = errors - mean - slope[..., None]*centered
        return (residuals*residuals).mean(axis=-1)

    grid = np.linspace(0, hi, 33)
    index = int(np.argmin(profile(grid)))
    lo, upper = grid[max(0, index-1)], grid[min(len(grid)-1, index+1)]
    for _ in range(16):
        first, second = lo+(upper-lo)/3, upper-(upper-lo)/3
        if profile(first) <= profile(second):
            upper = second
        else:
            lo = first
    final = np.array([grid[index], (lo+upper)/2])
    k = final[np.argmin(profile(final))]
    remainder = contrasts - inverse(k, lengths)[2]
    slope = (remainder @ centered) / energy
    return float(k), float(slope)


def latency_pattern(rng, lengths, regime):
    amplitude = rng.uniform(0.018, SLOPE_CAP)*rng.choice([-1, 1])
    a, b = lengths.min(), lengths.max()
    duration_center = (a+b)/2
    slope = 0.0 if regime == "constant" else amplitude
    bounded_curvature = np.zeros_like(lengths)
    if regime == "curved":
        scaled = (lengths-duration_center)/(b-a)
        bounded_curvature = 4*CURVE_CAP*scaled**2*rng.choice([-1, 1])
    return slope*(lengths-duration_center)+bounded_curvature, slope


def repeated_fit(params):
    seed, law, k, sigma_ms, regime = params
    rng = np.random.default_rng(seed)
    train, lengths, contrasts, _, _, _, targets, true_lengths = acquisition(
        rng, k, law, sigma_ms, "matched")
    latency, slope = latency_pattern(rng, true_lengths, regime)
    observed = contrasts + latency
    endpoints = design(lengths, BUDGET, "spread", rng)
    random = design(lengths, BUDGET, "random", rng)
    three = duration_design(lengths)
    methods = ((0.0, np.nan),
               (fit_drag(lengths[endpoints], observed[endpoints])[0], 0.0),
               affine_latency_fit(lengths[endpoints], observed[endpoints]),
               affine_latency_fit(lengths[random], observed[random]),
               affine_latency_fit(lengths[three], observed[three]),
               (fit_drag(lengths[endpoints], contrasts[endpoints])[0], slope))
    output = []
    for name, (estimated_k, estimated_slope) in zip(POLICIES, methods):
        model = fit_from_impacts(estimated_k, train)
        errors = []
        for key in ("low", "same", "high"):
            factor, previous, actual, _ = targets[key]
            prediction, _ = predict_flight(factor*estimated_k, model, previous)
            errors.append(1000*np.mean(abs(prediction-actual)))
        output.append((seed, law, k, sigma_ms, regime, name, estimated_k, slope,
                       estimated_slope, *errors))
    return output


def curved_information(lengths, y):
    """Construct chord contrasts for all triples with distinct endpoints."""
    ordered = np.argsort(lengths)
    t, contrasts = lengths[ordered], y[ordered]
    triples = np.array([(i, j, l) for i in range(len(t)-2)
                        for j in range(i+1, len(t)-1) for l in range(j+1, len(t))
                        if t[l] > t[i]], dtype=int).reshape(-1, 3)
    left, middle, right = triples.T
    weight = (t[right]-t[middle])/(t[right]-t[left])

    def secant_gap(values):
        return weight*values[left] + (1-weight)*values[right] - values[middle]

    def gap(k):
        return secant_gap(inverse(k, t)[2])

    return gap, secant_gap(contrasts)


def affine_interval(lengths, y, error, hi=0.6):
    # r_k'' is strictly increasing in k when sqrt(G*k)*T stays below this threshold.
    xmax = np.sqrt(8.0)
    zmax = np.arctan(xmax)+np.arcsinh(xmax)
    if np.sqrt(G*hi)*lengths.max() >= zmax:
        raise ValueError("Certificate interval exceeds the guaranteed monotonicity range")
    if lengths.min() == lengths.max():
        return (0.0, hi) if np.ptp(y) <= 2*error else (np.nan, np.nan)
    gap, observed = curved_information(lengths, y)
    lower, upper = observed-2*error, observed+2*error
    if np.any((upper < 0) | (lower > gap(hi))):
        return np.nan, np.nan

    lo_x, hi_x, lo_y, hi_y = 0.0, hi, 0.0, hi
    for _ in range(24):
        x, y = (lo_x+hi_x)/2, (lo_y+hi_y)/2
        if np.any(gap(x) < lower):
            lo_x = x
        else:
            hi_x = x
        if np.all(gap(y) <= upper):
            lo_y = y
        else:
            hi_y = y
    return (lo_x, hi_y) if lo_x <= hi_y else (np.nan, np.nan)


def bounded_fit(params):
    seed, k, error_ms, regime = params
    rng = np.random.default_rng(seed)
    speeds = rng.uniform(0.42, 6, 80)
    times, _, ascent, _ = flight(k, speeds)
    impact_limit, apex_limit = 0.0005, error_ms/1000
    left, right = rng.uniform(-impact_limit, impact_limit, (2, len(times)))
    measured = times+right-left
    contrast = times/2-ascent+(left+right)/2 + rng.uniform(-apex_limit, apex_limit, len(times))
    contrast += rng.uniform(-0.024, 0.024)+latency_pattern(rng, times, regime)[0]
    base_budget = apex_limit+(1+2*SLOPE_CAP)*impact_limit
    selections = {"endpoints": design(measured, BUDGET, "spread", rng),
                  "random": design(measured, BUDGET, "random", rng),
                  "three": duration_design(measured)}
    output = []
    for policy, indices in selections.items():
        for label, eps in (("affine_only", base_budget), ("bounded_remainder", base_budget+CURVE_CAP)):
            if label == "bounded_remainder" and policy != "three":
                continue
            lo, hi = affine_interval(measured[indices], contrast[indices], eps)
            output.append((seed, k, error_ms, regime, policy, label, lo, hi, hi-lo, lo <= k <= hi))
    return output


def exact_checks():
    for k in np.linspace(0, .6, 13):
        for t in (np.array([0.08, 0.40, 0.82]), np.array([0.31, 0.60, 1.22])):
            y = inverse(k, t)[2]+0.017-0.031*t
            est, slope = affine_latency_fit(t, y)
            assert abs(est-k) < 2e-5 and abs(slope+0.031) < 1e-5
            a, b = affine_interval(t, y, 1e-11)
            assert a-1e-10 <= k <= b+1e-10
    t = np.array([0.10, 0.62, 1.15])
    weight = (t[2]-t[1])/(t[2]-t[0])

    def contrast(k):
        # Solve for asinh(x), so very high drag does not overflow x.
        q = np.sqrt(G*k)
        lo, hi = np.maximum(0, q*t-np.pi/2), q*t
        for _ in range(55):
            mid = (lo+hi)/2
            above = mid+np.arctan(np.sinh(np.minimum(mid, 700))) > q*t
            lo, hi = np.where(above, lo, mid), np.where(above, mid, hi)
        return t/2-np.arctan(np.sinh(np.minimum((lo+hi)/2, 700)))/q

    def gap(k):
        u = contrast(k)
        return weight*u[0]+(1-weight)*u[2]-u[1]

    target = gap(0.25)
    lo, hi = 0.6, 1e5
    assert gap(lo) > target and gap(hi) < target
    for _ in range(70):
        mid = (lo+hi)/2
        if gap(mid) > target:
            lo = mid
        else:
            hi = mid
    r1, r2 = contrast(0.25), contrast((lo+hi)/2)
    adjusted = r2+np.polyval(np.polyfit(t, r1-r2, 1), t)
    assert np.max(abs(r1-adjusted)) < 1e-12
    return np.c_[t, r1, r2, adjusted, np.full(len(t), (lo+hi)/2)]


def design_efficiency():
    """Compare weak-drag placement with the nominal-k continuum optimum."""
    windows = [(a, b) for a, b in product((.05, .10, .25, .40, .60), (.55, .80, 1.05, 1.22))
               if b-a > .14]
    results = []
    for k, (a, b) in product(np.linspace(0, .6, 31), windows):
        t = np.linspace(a, b, 1601)
        if k == 0:
            derivative = G*t**3/96
        else:
            u, _, lead = inverse(k, t)
            h = np.hypot(1, u*np.sqrt(G*k)/G)
            # Differentiate r_k(T)=M(sqrt(G*k)T)/sqrt(G*k) at fixed T.
            drdt = (h-1)/(2*(h+1))
            derivative = (t*drdt-lead)/(2*k)
        gap = np.linspace(derivative[0], derivative[-1], len(t))-derivative
        weak = np.sqrt((a*a+a*b+b*b)/3)
        best = np.argmax(gap)
        efficiency = (np.interp(weak, t, gap)/gap[best])**2
        results.append((k, a, b, weak, t[best], efficiency))
    return results


def run_grid(pool, name, work, evaluator, header):
    with (ROOT / "results" / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for i, rows in enumerate(pool.map(evaluator, work, chunksize=8), 1):
            writer.writerows(rows)
            if i % 384 == 0 or i == len(work):
                print(f"{name} {i}/{len(work)} cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--bounds-only", action="store_true")
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args()
    checks = exact_checks()
    np.savetxt(ROOT/"results"/"latency_equivalence.csv", checks, delimiter=",", comments="",
               header="duration,contrast_at_0.25,contrast_high_drag,adjusted_contrast,alternate_drag")
    np.savetxt(ROOT/"results"/"latency_design_efficiency.csv", design_efficiency(), delimiter=",",
               comments="", header="k,lower,upper,weak_interior,nominal_interior,information_ratio")
    if args.checks_only:
        raise SystemExit(0)
    point_cases = list(product(range(41600, 41664), LAWS, DRAGS, (.25, 1.0, 3.0), REGIMES))
    bound_cases = list(product(range(44900, 45124), DRAGS, (1.0, 3.0), REGIMES))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if not args.bounds_only:
            run_grid(pool, "latency_trials.csv", point_cases, repeated_fit,
                     ("seed", "law", "k", "apex_sd_ms", "regime", "policy", "estimated_k", "slope",
                      "estimated_slope", "low_mae_ms", "same_mae_ms", "high_mae_ms"))
        run_grid(pool, "latency_bounds.csv", bound_cases, bounded_fit,
                 ("seed", "k", "apex_bound_ms", "regime", "policy", "model", "lo", "hi", "width", "covers"))
