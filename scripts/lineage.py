#!/usr/bin/env python
"""Phase 1 of the self-play study: did self-play converge inside its own lineage?

For each sp0 run, plays every saved policy against every other at one table (2 A + 2 B, no
bots) and writes the antisymmetric matrix of per-seat profit gaps. Evaluation only.

    python scripts/lineage.py                 # every sp0 run; skips runs already done
    python scripts/lineage.py --report        # tables from files already written
    python scripts/lineage.py --stage splong --every 4    # the 100M runs (10 policies again)

The report gives, per arm:
  lineage matrix    how often a later policy beats an earlier one, and the share of decided
                    triples that are cyclic (stats.cyclic_triples)
  BR over time      best-response gain against the checkpoints of stage sp1
                    (python scripts/run_grid.py --stage sp1), where those runs exist

Policies are every `--every`-th checkpoint plus final.pkl. Writes runs/lineage/<arm>/seed<k>.json
(runs/lineage_<stage>/ for a stage other than sp0).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
Z = 2.0  # A pair is decided if its gap is more than this many standard errors from zero.


def policies(run_dir: Path, every: int) -> list[Path]:
    return sorted(run_dir.glob("ck_*.pkl"))[::every] + [run_dir / "final.pkl"]


def play_run(run_dir: Path, every: int, games: int, seed: int) -> dict:
    import jax

    from figgie import match as M
    from figgie.entmax import HeadConfig
    from figgie.ppo import load_checkpoint
    from figgie.rules import EnvConfig

    cks = [load_checkpoint(f) for f in policies(run_dir, every)]
    env = EnvConfig(**cks[0]["config"]["env"])
    head = HeadConfig(**cks[0]["config"]["head"])
    assert all(c["config"]["env"] == cks[0]["config"]["env"] and c["config"]["head"] == cks[0]["config"]["head"] for c in cks)
    n = len(cks)
    gap, se, win = np.zeros((n, n)), np.zeros((n, n)), np.full((n, n), 0.5)
    key = jax.random.PRNGKey(seed)
    for i in range(n):
        for j in range(i + 1, n):
            key, sub = jax.random.split(key)
            a, b = cks[i], cks[j]
            # The same seats tuple for every pair, so the match is compiled once per arm.
            res = M.play(env, (head,) * 4, sub, games, {0: a["params"], 1: a["params"], 2: b["params"], 3: b["params"]},
                         {0: a["alpha"], 1: a["alpha"], 2: b["alpha"], 3: b["alpha"]})
            d = res.profit[:, :2].mean(axis=1) - res.profit[:, 2:].mean(axis=1)  # Paired within each game.
            gap[i, j], gap[j, i] = d.mean(), -d.mean()
            se[i, j] = se[j, i] = d.std() / np.sqrt(len(d))
            win[i, j] = res.wins[:, :2].sum(axis=1).mean()
            win[j, i] = 1.0 - win[i, j]
        print(f"  {run_dir.name}: policy {i + 1}/{n} done", flush=True)
    return {
        "run": str(run_dir), "games": games,
        "labels": [f.stem for f in policies(run_dir, every)],
        "env_steps": [int(c["env_steps"]) for c in cks],
        "gap": gap.tolist(), "gap_se": se.tolist(), "win_share": win.tolist(),
    }


def summarise(m: dict) -> dict:
    """One run's matrix as scalars. Policies are in training order, so j > i means j is later."""
    from figgie import stats

    gap, se = np.asarray(m["gap"]), np.asarray(m["gap_se"])
    out = stats.cyclic_triples(gap, se, Z)
    upper = np.triu_indices(len(gap), 1)
    later_minus_earlier = -gap[upper]
    decided = np.abs(gap[upper]) > Z * se[upper]
    out["later_wins"] = int((later_minus_earlier[decided] > 0).sum())
    out["worst_regression"] = float(-later_minus_earlier.min())  # Largest gap an earlier policy holds over a later one.
    out["final_vs_first"] = float(gap[-1, 0])
    out["final_vs_previous"] = float(gap[-1, -2])
    return out


def report(runs_dir: Path, out_dir: Path, stage: str = "sp0"):
    from figgie import grid, stats

    fmt = lambda iv: f"{iv.median:+.1f} [{iv.low:+.1f}, {iv.high:+.1f}]" if iv.n else "—"
    share = lambda num, den: f"{num}/{den} ({100 * num / den:.0f}%)" if den else "0/0"
    summary = {"lineage": {}, "br": {}}

    print("\nLineage matrix: 2 A + 2 B tables, gaps in dollars per seat per game. Counts are summed over "
          f"seeds; dollar columns are medians over seeds. A pair is decided beyond {Z:g} SE.\n")
    print("| Arm | Seeds | Decided pairs | Later beats earlier | Cyclic / decided triples | Worst regression | Final − first | Final − previous |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for arm in grid.HEAD_ARMS:
        rows = [summarise(json.loads(f.read_text())) for f in sorted((out_dir / arm).glob("seed*.json"))]
        if not rows:
            continue
        tot = lambda k: sum(r[k] for r in rows)
        med = lambda k: float(np.median([r[k] for r in rows]))
        print(f"| {arm} | {len(rows)} | {share(tot('decided_pairs'), tot('pairs'))} | "
              f"{share(tot('later_wins'), tot('decided_pairs'))} | {share(tot('cyclic_triples'), tot('decided_triples'))} | "
              f"{med('worst_regression'):+.1f} | {med('final_vs_first'):+.1f} | {med('final_vs_previous'):+.1f} |")
        summary["lineage"][arm] = {"seeds": len(rows), "by_seed": rows}

    print("\nBest-response gain against 3 frozen copies of the checkpoint, dollars per game, "
          "median over target seeds [95% bootstrap interval]\n")
    print("| Arm | Point | Seeds | " + " | ".join(grid.SP1_ATTACKERS) + " | Best attacker |")
    print("| --- | --- | --- | " + " | ".join("---" for _ in grid.SP1_ATTACKERS) + " | --- |")
    for arm in grid.HEAD_ARMS:
        cell = runs_dir / stage / "P30_K0" / arm
        points = sorted({d.name for d in cell.glob("lam*/seed*/sp1/*")}, key=lambda x: (x == "final", x))
        for point in points:
            by_seed = {}
            for d in sorted(cell.glob(f"lam*/seed*/sp1/{point}")):
                got = {a: json.loads((d / a / "best_response.json").read_text())["profit"]
                       for a in grid.SP1_ATTACKERS if (d / a / "best_response.json").exists()}
                if got:
                    by_seed[int(d.parts[-3][4:])] = got
            if not by_seed:
                continue
            cols = [stats.bootstrap_median([g.get(a) for g in by_seed.values()]) for a in grid.SP1_ATTACKERS]
            best = stats.bootstrap_median([max(g.values()) for g in by_seed.values()])
            print(f"| {arm} | {point} | {len(by_seed)} | " + " | ".join(fmt(c) for c in cols) + f" | {fmt(best)} |")
            summary["br"].setdefault(arm, {})[point] = {"by_seed": by_seed, "best": best.__dict__}
    if not summary["br"]:
        print("(no sp1 best responses yet)")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out_dir}/summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--stage", default="sp0", help="Stage whose P30_K0 runs to play (sp0, splong, spmix, spleague).")
    ap.add_argument("--out", default=None, help="Default <runs-dir>/lineage, or lineage_<stage> for other stages.")
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--every", type=int, default=2, help="Use every n-th checkpoint (2: updates 50, 90, ..., 370), plus the final.")
    ap.add_argument("--games", type=int, default=8192, help="Games per pair (gap SE about $0.6 at 8,192).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true", help="Only print the tables from existing files.")
    args = ap.parse_args()
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out) if args.out else runs_dir / ("lineage" if args.stage == "sp0" else f"lineage_{args.stage}")

    if args.report:
        os.environ["JAX_PLATFORMS"] = "cpu"  # Reads JSON only; keep the figgie import off the GPU.
    else:
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    from figgie import grid

    if not args.report:
        for arm in args.arms or grid.HEAD_ARMS:
            for run_dir in sorted((runs_dir / args.stage / "P30_K0" / arm).glob("lam*/seed*")):
                seed = int(run_dir.name[4:])
                f = out_dir / arm / f"seed{seed}.json"
                if (args.seeds is not None and seed not in args.seeds) or not (run_dir / "final.pkl").exists():
                    continue
                if f.exists() and not args.force:
                    print(f"{arm} seed {seed}: already done, skipping.")
                    continue
                print(f"{arm} seed {seed}: {len(policies(run_dir, args.every))} policies", flush=True)
                result = play_run(run_dir, args.every, args.games, args.seed + seed)
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(result, indent=2))
    report(runs_dir, out_dir, args.stage)


if __name__ == "__main__":
    main()
