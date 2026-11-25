#!/usr/bin/env python
"""Gate S1 of the self-play study: the sp0 runs reproduce the main grid and their checkpoints load.

Reads JSON and pickles only; no games are played, so it runs in seconds on CPU:

    python scripts/gate_s1.py

For each sp0 run it compares `final.json` with the main-grid run of the same arm, lambda and
seed, and checks that the `ck_*.pkl` files load and sit on the pool's snapshot schedule.

Training is not bit-reproducible on GPU, so a twin can be a different policy from the same seed.
The per-run z (against evaluation standard error) is therefore shown but not gated on: it
measures two policies' difference with one policy's noise. The gate is per arm: the sp0 and
main-grid means must agree within --z standard errors, using the spread across seeds.
Exits 1 if any run is missing or off schedule, or an arm's mean has moved.
"""
import argparse
import json
import os
import pickle
import statistics
import sys
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"  # figgie.rules builds jnp arrays at import; keep off the GPU.

from figgie import grid  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def check_checkpoints(d: Path) -> tuple[list[int], str]:
    """Updates of the saved checkpoints, and a problem description ('' if none)."""
    cfg = json.loads((d / "config.json").read_text())
    updates = []
    for f in sorted(d.glob("ck_*.pkl")):
        with open(f, "rb") as fh:
            ck = pickle.load(fh)
        if "params" not in ck or ck.get("update") != int(f.stem[3:]):
            return updates, f"{f.name} is malformed"
        updates.append(ck["update"])
    if not updates:
        return updates, "no checkpoints"
    every = cfg["snapshot_every"] * cfg["checkpoint_every"]
    expected = list(range(updates[0], updates[-1] + 1, every))
    if updates != expected or updates[0] < cfg["snapshot_warmup"]:
        return updates, f"off schedule: {updates}"
    return updates, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--z", type=float, default=3.0, help="Largest allowed gap between arm means, in standard errors of the difference.")
    args = ap.parse_args()
    runs_dir = Path(args.runs_dir)

    bad, exact, by_arm = [], 0, {}
    # The lambda directory comes from the sweep (run_grid.best_lambdas), so find it on disk
    # instead of assuming the default.
    runs = []
    for r in grid.sp0_runs():
        found = sorted((runs_dir / "sp0" / r.env.name / r.arm).glob(f"lam*/seed{r.seed}"))
        runs.append(found[0].relative_to(runs_dir).as_posix() if found else r.name.replace(f"lam{r.lam:g}", "lam?"))
    print(f"{'run':44s} {'ckpts':>11s} {'pool sp0':>9s} {'main':>7s} {'z':>6s} {'bayes3 z':>9s}")
    for name in runs:
        d = runs_dir / name
        twin = runs_dir / name.replace("sp0/", "main/", 1)
        if not (d / "final.json").exists() or not (twin / "final.json").exists():
            print(f"{name:44s} missing final.json ({'sp0' if not (d / 'final.json').exists() else 'main'})")
            bad.append(name)
            continue
        a, b = json.loads((d / "final.json").read_text()), json.loads((twin / "final.json").read_text())
        zs = {}
        for opp in ("pool", "bayes3"):
            se = (a[opp]["profit_se"] ** 2 + b[opp]["profit_se"] ** 2) ** 0.5
            zs[opp] = (a[opp]["profit"] - b[opp]["profit"]) / se
        exact += a["pool"]["profit"] == b["pool"]["profit"] and a["bayes3"]["profit"] == b["bayes3"]["profit"]
        updates, problem = check_checkpoints(d)
        span = f"{len(updates)}:{updates[0]}-{updates[-1]}" if updates else "none"
        print(f"{name:44s} {span:>11s} {a['pool']['profit']:+9.2f} {b['pool']['profit']:+7.2f} "
              f"{zs['pool']:+6.2f} {zs['bayes3']:+9.2f}  {problem}")
        if problem:
            bad.append(name)
        for opp in ("pool", "bayes3"):
            by_arm.setdefault((name.split("/")[2], opp), []).append((a[opp]["profit"], b[opp]["profit"]))

    print(f"\n{exact}/{len(runs)} runs reproduce the main grid's final.json exactly.")
    if exact < len(runs):
        print("Trajectories were not bit-identical, so these checkpoints are the history of equivalent "
              "runs, not of the reported ones.")
    print(f"\n{'arm':10s} {'vs':7s} {'sp0 mean':>9s} {'main mean':>10s} {'sd sp0':>7s} {'sd main':>8s} {'z':>6s}")
    for (arm, opp), pairs in by_arm.items():
        if len(pairs) < 2:
            continue
        x, y = [p[0] for p in pairs], [p[1] for p in pairs]
        sx, sy = statistics.stdev(x), statistics.stdev(y)
        se = (sx ** 2 / len(x) + sy ** 2 / len(y)) ** 0.5
        z = (statistics.mean(x) - statistics.mean(y)) / se if se else 0.0
        print(f"{arm:10s} {opp:7s} {statistics.mean(x):+9.2f} {statistics.mean(y):+10.2f} {sx:7.2f} {sy:8.2f} {z:+6.2f}")
        if abs(z) > args.z:
            bad.append(f"{arm} vs {opp}")
    print(f"Gate S1: {'PASS' if not bad else 'FAIL ' + str(bad)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
