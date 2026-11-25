"""Median and 95% bootstrap interval over seeds; the spec's "supported" rule."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Interval:
    median: float
    low: float
    high: float
    n: int

    def excludes(self, value: float) -> bool:
        return self.n > 0 and (value < self.low or value > self.high)


def bootstrap_median(values, n_boot: int = 10_000, seed: int = 0, level: float = 0.95) -> Interval:
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return Interval(float("nan"), float("nan"), float("nan"), 0)
    rng = np.random.default_rng(seed)
    medians = np.median(rng.choice(x, size=(n_boot, len(x)), replace=True), axis=1)
    tail = (1 - level) / 2
    return Interval(float(np.median(x)), float(np.quantile(medians, tail)), float(np.quantile(medians, 1 - tail)), len(x))


def steps_to_reach(steps, returns, target: float, smooth: int = 3):
    """First env step where the smoothed curve reaches target; None if it never does."""
    y = np.asarray(returns, dtype=float)
    if len(y) == 0:
        return None
    kernel = min(smooth, len(y))
    smoothed = np.convolve(y, np.ones(kernel) / kernel, mode="valid")
    s = np.asarray(steps)[kernel - 1 :]
    hit = np.nonzero(smoothed >= target)[0]
    return int(s[hit[0]]) if len(hit) else None


def slope(x, y) -> float:
    """Least-squares slope, for 'does the gap grow with size' and 'is it flat in alpha'."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 2 or np.ptp(x[keep]) == 0:
        return float("nan")
    return float(np.polyfit(x[keep], y[keep], 1)[0])


def bootstrap_slope(x, y_per_seed, n_boot: int = 10_000, seed: int = 0) -> Interval:
    """Interval on the slope of y on x. y_per_seed is one list of seed values per x."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    groups = [np.asarray([v for v in g if v is not None and np.isfinite(v)], float) for g in y_per_seed]
    keep = [i for i, g in enumerate(groups) if len(g)]
    if len(keep) < 2:
        return Interval(float("nan"), float("nan"), float("nan"), 0)
    medians = [np.median(groups[i]) for i in keep]
    point = slope(x[keep], medians)
    samples = []
    for _ in range(n_boot):
        ys = [np.median(rng.choice(groups[i], size=len(groups[i]))) for i in keep]
        samples.append(slope(x[keep], ys))
    return Interval(point, float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975)), min(len(groups[i]) for i in keep))


def cyclic_triples(gap, se, z: float = 2.0) -> dict:
    """Intransitivity of an antisymmetric payoff matrix (`gap[i, j]` = i's profit minus j's).

    A pair is decided if |gap| > z * se. A triple counts only if all three of its pairs are
    decided, and is cyclic if they form a loop (i beats j, j beats k, k beats i, either way
    round). Undecided pairs are left out because noise around zero would read as cycles.
    """
    gap, se = np.asarray(gap, dtype=float), np.asarray(se, dtype=float)
    n = len(gap)
    beats = (gap > z * se).astype(int) - (gap < -z * se).astype(int)  # +1: row beats column.
    triples = decided = cyclic = 0
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                triples += 1
                a, b, c = beats[i, j], beats[j, k], beats[k, i]
                if a and b and c:
                    decided += 1
                    cyclic += a == b == c
    pairs = n * (n - 1) // 2
    return {"triples": triples, "decided_triples": decided, "cyclic_triples": int(cyclic),
            "pairs": pairs, "decided_pairs": int((np.triu(beats, 1) != 0).sum())}
