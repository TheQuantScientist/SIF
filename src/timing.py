import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np


G = 9.81


def apex_asymmetry(z, x):
    """Return half the difference between asinh(x) and atan(x), divided by z."""
    x2 = x * x
    series = x * x2 * (1 / 6 + x2 * (-1 / 8 + x2 * (11 / 112 - 31 * x2 / 384)))
    diff = np.where(x < 0.01, series, np.arcsinh(x) - np.arctan(x))
    return np.divide(diff, 2 * z, where=z != 0, out=np.zeros_like(x))


def flight(k, up):
    """Flight time, positive landing speed, ascent time and apex height."""
    up = np.asarray(up, dtype=float)
    if k == 0:
        return 2 * up / G, up, up / G, up**2 / (2 * G)
    q = np.sqrt(k * G)
    x = up * q / G
    ascent = np.arctan(x) / q
    return (ascent + np.arcsinh(x) / q, up / np.hypot(1, x), ascent,
            np.log1p(x*x) / (2 * k))


def inverse(k, duration):
    """Recover launch speed, landing speed, and apex midpoint contrast."""
    k, duration = np.broadcast_arrays(k, duration)
    q = np.sqrt(G * k)
    z = q * duration
    x = np.sinh(z / 2)
    for _ in range(9):
        inv = 1 / np.hypot(1, x)
        x -= (np.arctan(x) + np.arcsinh(x) - z) / (inv * (1 + inv))
    up = np.divide(G * x, q, where=q != 0, out=np.array(G * duration / 2))
    return up, up / np.hypot(1, x), duration * apex_asymmetry(z, x)


def fit_drag(lengths, contrast, sync=False, max_drag=0.6, variances=None):
    """Profile out the constant clock offset and minimize over one drag value."""
    weights = np.ones_like(lengths) if variances is None else 1 / variances
    weights = weights / weights.sum()

    def profile(k):
        residual = contrast - inverse(np.asarray(k)[..., None], lengths)[2]
        offset = 0 if sync else residual @ weights
        return (residual - np.expand_dims(offset, -1))**2 @ weights, offset

    grid = np.linspace(0, max_drag, 33)
    best = int(np.argmin(profile(grid)[0]))
    lo, hi = grid[max(0, best-1)], grid[min(best+1, len(grid)-1)]
    ratio = (np.sqrt(5) - 1) / 2
    left, right = hi - ratio*(hi-lo), lo + ratio*(hi-lo)
    low_value, high_value = profile([left, right])[0]
    for _ in range(17):
        if low_value < high_value:
            hi, right, high_value = right, left, low_value
            left = hi - ratio*(hi-lo)
            low_value = profile(left)[0]
        else:
            lo, left, low_value = left, right, high_value
            right = lo + ratio*(hi-lo)
            high_value = profile(right)[0]
    candidates = np.array([grid[best], (lo+hi)/2])
    losses, offsets = profile(candidates)
    index = np.argmin(losses)
    return float(candidates[index]), float(offsets if sync else offsets[index])


def design(lengths, size, rule, rng):
    order = np.argsort(lengths)
    if rule == "spread":
        lower = size // 2
        return np.r_[order[:lower], order[-(size-lower):]]
    if rule == "longest":
        return order[-size:]
    if rule == "shortest":
        return order[:size]
    if rule == "random":
        return rng.choice(len(lengths), size, replace=False)
    if rule == "full":
        return order
    if rule == "one_synchronized":
        return order[-1:]
    raise ValueError(f"Unknown design {rule!r}")


def feasible_drag(lengths, contrast, impact_bound, apex_bound, max_drag=0.6):
    """Intersect pairwise contrast bands after eliminating the clock offset."""
    order = np.argsort(lengths)
    durations, values = lengths[order], contrast[order]
    short, long = np.triu_indices(len(durations), k=1)
    if not len(short):
        return 0.0, max_drag
    tol = 2 * (impact_bound + apex_bound)
    difference = values[long] - values[short]

    def gap(k):
        rlong = inverse(k, durations[long])[2]
        rshort = inverse(k, durations[short])[2]
        return rlong - rshort

    admissible_low, admissible_high = difference - tol, difference + tol
    maximum = gap(max_drag)
    if np.any((admissible_high < 0) | (admissible_low > maximum)):
        return np.nan, np.nan

    # Each side is the intersection of monotone 1D pairwise constraints.
    def boundary(target, lower):
        lo, hi = 0.0, max_drag
        for _ in range(30):
            mid = (lo + hi) / 2
            pred = gap(mid)
            advance = (np.any(pred < target) if lower else np.all(pred <= target))
            if advance:
                lo = mid
            else:
                hi = mid
        return lo if lower else hi

    lower = boundary(admissible_low, lower=True)
    upper = boundary(admissible_high, lower=False)
    return (lower, upper) if lower <= upper else (np.nan, np.nan)


def fit_collision(speeds, ratios):
    """Regularized linear spline on the observed range, with constant tails."""
    knots = np.linspace(np.quantile(speeds, 0.02), np.quantile(speeds, 0.98), 11)
    scaled = np.clip((speeds - knots[0]) / (knots[1] - knots[0]), 0, len(knots)-1)
    basis = np.maximum(1 - np.abs(scaled[:, None] - np.arange(len(knots))), 0)
    second = np.diff(np.eye(len(knots)), n=2, axis=0)
    coeff = np.linalg.solve(basis.T @ basis + 0.7 * second.T @ second + 1e-5*np.eye(len(knots)),
                            basis.T @ ratios + 1e-5 * 0.75)
    return knots, np.clip(coeff, 0, 1)


def evaluate_collision(model, speeds):
    return np.interp(speeds, *model)


def collision_law(name, speeds):
    if name == "constant":
        return np.full_like(speeds, 0.8)
    if name == "decreasing":
        return 0.91 - 0.19 * (1 - np.exp(-speeds/2.4))
    if name == "increasing":
        return 0.62 + 0.29 * (1 - np.exp(-speeds/2.1))
    if name == "curved":
        return 0.78 + 0.12 * np.exp(-((speeds-2.7)/0.95)**2) - 0.018 * speeds
    raise ValueError(f"Unknown collision law {name!r}")
