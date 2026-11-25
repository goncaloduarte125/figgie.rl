#!/usr/bin/env python
"""Why does one arm win or lose at a mixed table? Split each seat's profit into its parts.

Same tables as scripts/crossplay.py (n A seats, the rest B, seed i against seed i), but
every trade is logged and each seat's profit is split exactly into

    profit = deal + taker edge + maker edge + bonus shift - burn

(see src/figgie/attribution.py). Trades inside an arm cancel across its seats, so an arm's
per-seat mean moves only through trades with the other arm, the majority bonus, and burn.

    python scripts/attribution.py                                  # entmax15 vs softmax, padding sweep
    python scripts/attribution.py --a sparsemax
    python scripts/attribution.py --a entmax15@lamx/lam0.003 --sizes P30_K1680
    python scripts/attribution.py --report
"""
import argparse
import json
from pathlib import Path

import numpy as np

from figgie import rules as R, stats

from crossplay import checkpoints, label

PARTS = ("profit", "deal", "taker_edge_vs_other", "maker_edge_vs_other", "bonus_shift", "burn")
PADDING = [e.name for e in R.PADDING_SWEEP]


def play_size(runs_dir, size, a, b, games, seed, tables):
    import jax

    from figgie import attribution as A
    from figgie.entmax import HeadConfig
    from figgie.ppo import load_checkpoint
    from figgie.rules import EnvConfig

    ca, cb = checkpoints(runs_dir, size, a), checkpoints(runs_dir, size, b)
    rows = []
    key = jax.random.PRNGKey(seed)
    for s in sorted(set(ca) & set(cb)):
        cka, ckb = load_checkpoint(ca[s]), load_checkpoint(cb[s])
        env = EnvConfig(**cka["config"]["env"])
        assert env == EnvConfig(**ckb["config"]["env"])
        head_a, head_b = HeadConfig(**cka["config"]["head"]), HeadConfig(**ckb["config"]["head"])
        for n_a in tables:
            seats = (head_a,) * n_a + (head_b,) * (4 - n_a)
            params = {i: cka["params"] if i < n_a else ckb["params"] for i in range(4)}
            alphas = {i: cka["alpha"] if i < n_a else ckb["alpha"] for i in range(4)}
            key, sub = jax.random.split(key)
            groups = A.by_group(A.play_attributed(env, seats, sub, games, params, alphas), range(n_a))
            assert groups["max_abs_residual"] < 0.05, groups["max_abs_residual"]  # The parts must sum to profit.
            rows.append({"seed": s, "n_a": n_a, "games": games, **groups})
            ga, gb = groups["a"], groups.get("b")
            line = f"{size} seed {s} {n_a}A+{4 - n_a}B | A: " + " ".join(f"{k.split('_vs_')[0]} {ga[k]:+.2f}" for k in PARTS)
            if gb:
                line += " | B: " + " ".join(f"{k.split('_vs_')[0]} {gb[k]:+.2f}" for k in PARTS)
            print(line, flush=True)
    return {"a": a, "b": b, "size": size, "rows": rows}


def report(out_dir: Path, a: str, b: str):
    fmt = lambda v: f"{np.median(v):+.1f}"
    print(f"\nPer-seat dollars per game, median over seeds. A = {a}, B = {b}.")
    print("Edges count trades against the other arm only. Gap = A profit - B profit.\n")
    print("| Size | Table | Arm | Profit | Deal | Taker edge | Maker edge | Bonus shift | Burn | Takes / makes vs other | Goal share of buys |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    summary = {}
    for env in R.ALL_SIZES:
        f = out_dir / f"{env.name}.json"
        if not f.exists():
            continue
        rows = json.loads(f.read_text())["rows"]
        for n_a in sorted({r["n_a"] for r in rows}):
            sel = [r for r in rows if r["n_a"] == n_a]
            for g, name in (("a", a), ("b", b)):
                if g not in sel[0]:
                    continue
                col = lambda k: [r[g][k] for r in sel]
                print(f"| {env.name} | {n_a} + {4 - n_a} | {name} | " + " | ".join(fmt(col(k)) for k in PARTS)
                      + f" | {np.median(col('takes_vs_other')):.1f} / {np.median(col('makes_vs_other')):.1f}"
                      + f" | {100 * np.median(col('buy_goal_frac')):.0f}% |")
                summary.setdefault(env.name, {}).setdefault(f"{n_a}v{4 - n_a}", {})[g] = {
                    k: stats.bootstrap_median(col(k)).__dict__ for k in PARTS + ("takes_vs_other", "makes_vs_other", "buy_goal_frac", "mean_price_paid")}
            if "b" in sel[0]:
                # How much of the A - B gap each part carries, per seed, then the median.
                gap = {k: [r["a"][k] - r["b"][k] for r in sel] for k in PARTS}
                gap["burn"] = [-v for v in gap["burn"]]
                summary[env.name][f"{n_a}v{4 - n_a}"]["gap"] = {k: stats.bootstrap_median(v).__dict__ for k, v in gap.items()}
                print(f"| {env.name} | {n_a} + {4 - n_a} | **gap** | " + " | ".join(f"**{fmt(gap[k])}**" for k in PARTS) + " | | |")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nFile: {out_dir}/summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="entmax15", help='Arm, or arm@stage/lamdir such as "entmax15@lamx/lam0.003".')
    ap.add_argument("--b", default="softmax")
    ap.add_argument("--sizes", nargs="*", default=PADDING)
    ap.add_argument("--tables", type=int, nargs="*", default=[1, 2, 3, 4], help="Numbers of A seats; 4 is four A copies.")
    ap.add_argument("--games", type=int, default=10_000)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.runs_dir) / "deep" / "attribution" / f"{label(args.a)}_vs_{label(args.b)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.report:
        for size in args.sizes:
            f = out_dir / f"{size}.json"
            if f.exists() and not args.force:
                print(f"{size}: already done, skipping.")
                continue
            result = play_size(Path(args.runs_dir), size, args.a, args.b, args.games, args.seed, tuple(args.tables))
            if result["rows"]:
                f.write_text(json.dumps(result, indent=2))
    report(out_dir, label(args.a), label(args.b))


if __name__ == "__main__":
    main()
