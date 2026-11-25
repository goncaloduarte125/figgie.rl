#!/usr/bin/env python
"""Is the sparse heads' edge only that sampled softmax is too hot?

Re-evaluates finished checkpoints with the logits divided by a temperature T (T = 0 is
argmax), against the fixed pool and 3 x Bayesian. Training is untouched. Every temperature
uses the same keys for a seed, so deals are shared and the comparison is paired.

The temperature is chosen on the lambda-sweep seeds (100, 101; P30_K0 only), which are
disjoint from the five main seeds it is then reported on, so the choice is not made on the
reported games. The Bayesian bot is also seated against the same pool as a reference.

    python scripts/temperature_eval.py                      # softmax, every size
    python scripts/temperature_eval.py --arms softmax entmax15 sparsemax
    python scripts/temperature_eval.py --report
"""
import argparse
import json
from pathlib import Path

import numpy as np

from figgie import rules as R, stats

ROOT = Path(__file__).resolve().parents[1]
TEMPS = (1.0, 0.7, 0.5, 0.35, 0.25, 0.0)
OPPONENTS = ("pool", "bayes3")


def seed_dirs(runs_dir: Path, stage: str, size: str, arm: str) -> dict:
    """{seed: run dir}. The main grid has one lambda per arm; the sweep uses softmax's 0.01 dir."""
    lam = "lam0.01" if stage == "lambda" else "*"
    return {int(f.parent.name[4:]): f.parent for f in sorted((runs_dir / stage / size / arm).glob(f"{lam}/seed*/final.pkl"))}


def evaluate(run_dir: Path, temps, games: int) -> dict:
    import jax

    from figgie import match as M
    from figgie.entmax import HeadConfig
    from figgie.ppo import load_checkpoint
    from figgie.rules import EnvConfig

    ck = load_checkpoint(run_dir / "final.pkl")
    env = EnvConfig(**ck["config"]["env"])
    head = HeadConfig(**ck["config"]["head"])
    seed = int(run_dir.name[4:])
    out = {}
    for t in temps:
        h = head._replace(temperature=float(t))
        keys = jax.random.split(jax.random.PRNGKey(7_000 + seed), len(OPPONENTS))
        row = {}
        for name, opp, key in zip(OPPONENTS, (M.FIXED_POOL, M.ALL_BAYES), keys):
            row[name] = M.evaluate_policy(env, h, ck["params"], ck["alpha"], key, games, opp)
        out[f"{t:g}"] = row
        print(f"{run_dir.parent.parent.name:10s} {run_dir.name} T={t:<4g} pool {row['pool']['profit']:+6.2f} ± "
              f"{row['pool']['profit_se']:.2f}  bayes3 {row['bayes3']['profit']:+6.2f}", flush=True)
    return out


def bot_reference(size: str, games: int) -> dict:
    """Each zoo bot in seat 0 against the fixed pool: what the agents' returns should be read against."""
    import jax

    from figgie import bots, match as M

    env = next(e for e in R.ALL_SIZES if e.name == size)
    out = {}
    for bot in (bots.BAYESIAN, bots.FAIRVALUE, bots.MARKETMAKER):
        res = M.play(env, (bot, *M.FIXED_POOL), jax.random.PRNGKey(31 + bot), games)
        out[bots.BOT_NAMES[bot]] = res.summary(0)
        print(f"{size:10s} {bots.BOT_NAMES[bot]:11s} in seat 0 vs pool: {out[bots.BOT_NAMES[bot]]['profit']:+6.2f} "
              f"± {out[bots.BOT_NAMES[bot]]['profit_se']:.2f}", flush=True)
    return out


def _median(d: dict, arm: str, t: str, opp: str):
    vals = [seeds[t][opp]["profit"] for seeds in d.get(arm, {}).values() if t in seeds]
    return stats.bootstrap_median(vals), vals


def report(result: dict, temps):
    fmt = lambda iv: f"{iv.median:+.1f} [{iv.low:+.1f}, {iv.high:+.1f}]" if iv.n else "—"
    sweep = result.get("selection", {})
    best_t = None
    if sweep:
        means = {t: float(np.mean([s[t]["pool"]["profit"] for s in sweep.values() if t in s])) for t in next(iter(sweep.values()))}
        best_t = max(means, key=means.get)
        print(f"\nTemperature chosen on the sweep seeds (P30_K0 softmax, seeds {sorted(sweep)}): T = {best_t}")
        print("  " + "  ".join(f"T={t}: {v:+.1f}" for t, v in means.items()))
    ts = [f"{t:g}" for t in temps]
    for opp in OPPONENTS:
        print(f"\nReturn vs {opp}, median over seeds [95% bootstrap interval]\n")
        print("| Size | Arm | " + " | ".join(f"T = {t}" if t != "0" else "argmax" for t in ts) + " |")
        print("| --- | --- |" + " --- |" * len(ts))
        for size, arms in result["sizes"].items():
            for arm in arms:
                print(f"| {size} | {arm} | " + " | ".join(fmt(_median(arms, arm, t, opp)[0]) for t in ts) + " |")
    print("\nGain from temperature, same seed and deals: return at T minus return at T = 1, vs the fixed pool\n")
    print("| Size | Arm | " + " | ".join(f"T = {t}" if t != "0" else "argmax" for t in ts if t != "1") + " |")
    print("| --- | --- |" + " --- |" * (len(ts) - 1))
    for size, arms in result["sizes"].items():
        for arm, seeds in arms.items():
            gain = lambda t: stats.bootstrap_median([s[t]["pool"]["profit"] - s["1"]["pool"]["profit"] for s in seeds.values() if t in s and "1" in s])
            print(f"| {size} | {arm} | " + " | ".join(fmt(gain(t)) for t in ts if t != "1") + " |")
    if best_t is not None:
        print(f"\nGap that survives: sparse arm at T = 1 minus softmax, each seed minus the softmax median, vs the fixed pool\n")
        print(f"| Size | Arm | vs softmax at T = 1 | vs softmax at T = {best_t} | Share of gap left |")
        print("| --- | --- | --- | --- | --- |")
        for size, arms in result["sizes"].items():
            _, soft1 = _median(arms, "softmax", "1", "pool")
            _, softb = _median(arms, "softmax", best_t, "pool")
            for arm in ("entmax15", "sparsemax"):
                ref = result.get("sparse_final", {}).get(size, {}).get(arm)
                if not ref or not soft1 or not softb:
                    continue
                g1 = stats.bootstrap_median([v - float(np.median(soft1)) for v in ref])
                gb = stats.bootstrap_median([v - float(np.median(softb)) for v in ref])
                share = gb.median / g1.median if g1.median else float("nan")
                print(f"| {size} | {arm} | {fmt(g1)} | {fmt(gb)} | {100 * share:.0f}% |")
    if result.get("bots"):
        print("\nBots in seat 0 against the same pool\n")
        print("| Size | " + " | ".join(next(iter(result["bots"].values()))) + " |")
        print("| --- |" + " --- |" * 3)
        for size, b in result["bots"].items():
            print(f"| {size} | " + " | ".join(f"{v['profit']:+.1f} ± {v['profit_se']:.1f}" for v in b.values()) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--arms", nargs="*", default=["softmax"])
    ap.add_argument("--sizes", nargs="*", default=[e.name for e in R.ALL_SIZES])
    ap.add_argument("--temps", nargs="*", type=float, default=list(TEMPS))
    ap.add_argument("--seeds", nargs="*", type=int, default=None, help="Main seeds to use; default all.")
    ap.add_argument("--games", type=int, default=10_000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--report", action="store_true", help="Only print tables from the existing file.")
    args = ap.parse_args()
    runs_dir = Path(args.runs_dir)
    out = Path(args.out) if args.out else runs_dir / "deep" / "temperature.json"
    result = json.loads(out.read_text()) if out.exists() else {}
    result.setdefault("sizes", {})
    result.setdefault("bots", {})
    result.setdefault("sparse_final", {})

    def save():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))

    if not args.report:
        if "selection" not in result:
            sweep = seed_dirs(runs_dir, "lambda", "P30_K0", "softmax")
            result["selection"] = {str(s): evaluate(d, args.temps, args.games) for s, d in sweep.items()}
            save()
        for size in args.sizes:
            if size not in result["bots"]:
                result["bots"][size] = bot_reference(size, args.games)
            result["sparse_final"][size] = {
                arm: [json.loads((d / "final.json").read_text())["pool"]["profit"]
                      for d in seed_dirs(runs_dir, "main", size, arm).values()]
                for arm in ("entmax15", "sparsemax")
            }
            for arm in args.arms:
                done = result["sizes"].setdefault(size, {}).setdefault(arm, {})
                for seed, d in seed_dirs(runs_dir, "main", size, arm).items():
                    if (args.seeds is None or seed in args.seeds) and str(seed) not in done:
                        done[str(seed)] = evaluate(d, args.temps, args.games)
                        save()
    report(result, args.temps)
    print(f"\nFile: {out}")


if __name__ == "__main__":
    main()
