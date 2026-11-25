#!/usr/bin/env python
"""Gate-free report for hypothesis S6 of the self-play study: the league-trained heads compared.

S6 asks whether entmax-1.5's edge over softmax survives when both train against the same shared
league. It is falsified if the 95% interval of the entmax-1.5 minus softmax difference includes
zero on all three measurements:

  fixed pool   `final.json` of the spleague runs (fixed bot pool, and 3 x Bayesian beside it). Every
               bot type in both is in the training zoo, so neither is held out.
  held-out     1 league learner against 3 copies of a main-grid P30_K0 final, none of which was
               ever a league member or training opponent (crossplay --tables 1)
  head-to-head league entmax-1.5 against league softmax at one table, per-seat gap paired
               within each game, averaged over the 1v3, 2v2 and 3v1 tables (crossplay)

Intervals are bootstraps of the mean difference. Held-out resamples learner seeds within each arm
and held-out opponents jointly (both arms face the same opponents). Head-to-head resamples the
seeds of each side independently. Sparsemax is reported beside softmax for context; it is not
part of S6.

Also prints, if the files exist, league against plain (`sp0`) head-to-head per head: the measure
of S4's cost that does not use the training bots.

Inputs, all P30_K0, every seed pair (--all-pairs):

    # head-to-head, league vs league
    python scripts/crossplay.py --sizes P30_K0 --all-pairs --a entmax15@spleague/lam0.01 --b softmax@spleague/lam0.01
    python scripts/crossplay.py --sizes P30_K0 --all-pairs --a sparsemax@spleague/lam0.003 --b softmax@spleague/lam0.01
    # held-out: 1 league learner + 3 copies of a main-grid final, for each league arm x held-out head
    python scripts/crossplay.py --sizes P30_K0 --all-pairs --tables 1 --a <arm>@spleague/<lam> --b <softmax|entmax15|sparsemax>
    # optional, S4 without bots: league vs plain of the same head
    python scripts/crossplay.py --sizes P30_K0 --all-pairs --a <arm>@spleague/<lam> --b <arm>@sp0/<lam>

Then:

    python scripts/s6_report.py        # reads JSON only; does not import figgie or touch the GPU
"""
import argparse
import json
from pathlib import Path

import numpy as np

SIZE = "P30_K0"
LAM = {"softmax": "lam0.01", "entmax15": "lam0.01", "sparsemax": "lam0.003"}
NAME = {"softmax": "softmax", "entmax15": "entmax-1.5", "sparsemax": "sparsemax"}
N_BOOT = 10_000


def league(arm: str) -> str:
    return f"{arm}@spleague/{LAM[arm]}"


def label(spec: str) -> str:
    return spec.replace("@", "-").replace("/", "-")  # Same as crossplay.label at temperature 1.


def crossplay_rows(runs_dir: Path, a: str, b: str):
    f = runs_dir / "crossplay" / f"{label(a)}_vs_{label(b)}" / f"{SIZE}.json"
    return json.loads(f.read_text())["rows"] if f.exists() else None


def interval(samples, point):
    return point, float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def fmt(iv):
    m, lo, hi = iv
    flag = "" if lo <= 0 <= hi else " *"
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]{flag}"


def fixed_pool(runs_dir: Path, arm: str, which: str) -> np.ndarray:
    files = sorted((runs_dir / "spleague" / SIZE / arm / LAM[arm]).glob("seed*/final.json"))
    return np.array([json.loads(f.read_text())[which]["profit"] for f in files])


def diff_independent(x, y, rng):
    """Mean of x minus mean of y, resampling each independently."""
    s = [rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(N_BOOT)]
    return interval(s, x.mean() - y.mean())


def heldout_matrix(runs_dir: Path, arm: str):
    """[learner seed, held-out opponent] profit per seat of the learner, opponents across all heads."""
    cols, mats = [], []
    for opp in LAM:
        rows = crossplay_rows(runs_dir, league(arm), opp)
        if rows is None:
            return None, None
        rows = [r for r in rows if r["n_a"] == 1]
        seeds_a = sorted({r["seed_a"] for r in rows})
        seeds_b = sorted({r["seed_b"] for r in rows})
        m = np.full((len(seeds_a), len(seeds_b)), np.nan)
        for r in rows:
            m[seeds_a.index(r["seed_a"]), seeds_b.index(r["seed_b"])] = r["profit_a"]
        mats.append(m)
        cols += [(opp, s) for s in seeds_b]
    return np.concatenate(mats, axis=1), cols


def diff_heldout(ma, mb, rng, cols=None):
    """Learner rows resampled per arm, opponent columns resampled jointly."""
    if cols is not None:
        ma, mb = ma[:, cols], mb[:, cols]
    point = np.nanmean(ma) - np.nanmean(mb)
    s = []
    for _ in range(N_BOOT):
        c = rng.integers(0, ma.shape[1], ma.shape[1])
        ra, rb = rng.integers(0, ma.shape[0], ma.shape[0]), rng.integers(0, mb.shape[0], mb.shape[0])
        s.append(np.nanmean(ma[ra][:, c]) - np.nanmean(mb[rb][:, c]))
    return interval(s, point)


def h2h(runs_dir: Path, a: str, b: str, rng):
    """Per-seat gap of A minus B, mean over the three table compositions, [seed A, seed B]."""
    rows = crossplay_rows(runs_dir, a, b)
    if rows is None:
        return None
    seeds_a = sorted({r["seed_a"] for r in rows})
    seeds_b = sorted({r["seed_b"] for r in rows})
    g = np.zeros((len(seeds_a), len(seeds_b)))
    n = np.zeros_like(g)
    for r in rows:
        if r["gap"] is None:
            continue
        i, j = seeds_a.index(r["seed_a"]), seeds_b.index(r["seed_b"])
        g[i, j] += r["gap"]
        n[i, j] += 1
    g = np.where(n > 0, g / np.maximum(n, 1), np.nan)
    s = []
    for _ in range(N_BOOT):
        ra, rb = rng.integers(0, g.shape[0], g.shape[0]), rng.integers(0, g.shape[1], g.shape[1])
        s.append(np.nanmean(g[ra][:, rb]))
    return interval(s, float(np.nanmean(g))), g.shape


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out", default=None, help="Default: runs/crossplay/s6_summary.json")
    args = ap.parse_args()
    runs_dir = Path(args.runs_dir)
    rng = np.random.default_rng(0)
    out = {}

    print("\nS6: league-trained arm minus league-trained softmax, $ per game, mean [95% bootstrap]; * = excludes 0\n")
    print("| Measurement | entmax-1.5 − softmax | sparsemax − softmax |")
    print("| --- | --- | --- |")
    for which, name in (("pool", "Fixed bot pool (bot types in training)"), ("bayes3", "3 x Bayesian (bot type in training)")):
        base = fixed_pool(runs_dir, "softmax", which)
        ivs = [diff_independent(fixed_pool(runs_dir, arm, which), base, rng) for arm in ("entmax15", "sparsemax")]
        print(f"| {name} | " + " | ".join(map(fmt, ivs)) + " |")
        out[which] = dict(zip(("entmax15", "sparsemax"), ivs))

    held = {arm: heldout_matrix(runs_dir, arm) for arm in LAM}
    if all(m is not None for m, _ in held.values()):
        ms, cols = held["softmax"]
        for opp in [None, *LAM]:
            sel = None if opp is None else [k for k, (o, _) in enumerate(cols) if o == opp]
            ivs = [diff_heldout(held[arm][0], ms, rng, sel) for arm in ("entmax15", "sparsemax")]
            name = "Held-out finals, all heads" if opp is None else f"  held-out {NAME[opp]} only"
            print(f"| {name} | " + " | ".join(map(fmt, ivs)) + " |")
            out[f"heldout_{opp or 'all'}"] = dict(zip(("entmax15", "sparsemax"), ivs))
    else:
        missing = [arm for arm, (m, _) in held.items() if m is None]
        print(f"| Held-out finals | missing crossplay for league {', '.join(missing)} | |")

    r_es = h2h(runs_dir, league("entmax15"), league("softmax"), rng)
    r_ss = h2h(runs_dir, league("sparsemax"), league("softmax"), rng)
    cell = lambda r: fmt(r[0]) + f" ({r[1][0]}x{r[1][1]} pairs)" if r else "not run"
    print(f"| Head-to-head (league vs league) | {cell(r_es)} | {cell(r_ss)} |")
    out["h2h"] = {"entmax15": r_es and r_es[0], "sparsemax": r_ss and r_ss[0]}

    print("\nS6 is falsified only if all three S6 rows (fixed pool, held-out all heads, head-to-head) include 0 for entmax-1.5.")

    rows = []
    for arm in LAM:
        r = h2h(runs_dir, league(arm), f"{arm}@sp0/{LAM[arm]}", rng)
        if r:
            rows.append(f"| {NAME[arm]} | {cell(r)} |")
            out[f"s4_h2h_{arm}"] = r[0]
    if rows:
        print("\nS4 without bots: league-trained minus plain (sp0) of the same head, head-to-head\n")
        print("| Head | League − plain |\n| --- | --- |")
        print("\n".join(rows))

    f = Path(args.out) if args.out else runs_dir / "crossplay" / "s6_summary.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {f}")


if __name__ == "__main__":
    main()
