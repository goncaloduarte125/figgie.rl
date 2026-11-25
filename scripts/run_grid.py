#!/usr/bin/env python
"""Run grid stages across GPUs, skipping finished runs so it can be resumed.

Jobs inherit the calling session's environment, so they run on whatever GPU it can see.
For several GPUs, use one session per GPU, each with its own --shard:

    python scripts/run_grid.py --stage lambda --jobs 2 --shard 0/4
    python scripts/run_grid.py --stage main   --jobs 2 --shard 0/4
    python scripts/run_grid.py --stage h5     --jobs 2 --shard 0/4
    python scripts/run_grid.py --stage trunc  --jobs 2 --shard 0/4
    python scripts/run_grid.py --stage eval   --shard 0/4
    python scripts/run_grid.py --stage br     --shard 0/4
    python scripts/run_grid.py --stage lamx   --jobs 2 --shard 0/4   # head x lambda at K = 1,680
    python scripts/run_grid.py --stage margin --jobs 2 --shard 0/4   # support-margin BC, first version (failed)
    python scripts/run_grid.py --stage margin2 --jobs 2 --shard 0/4  # margin on undemonstrated actions only
    python scripts/run_grid.py --stage br2    --jobs 2 --shard 0/4   # three more attackers per target
    python scripts/run_grid.py --stage sp0    --jobs 2 --shard 0/4   # P30_K0 again, keeping checkpoints
    python scripts/run_grid.py --stage sp1    --jobs 2 --shard 0/4   # best responses along the sp0 lineages
    python scripts/run_grid.py --stage splong --jobs 2 --shard 0/4   # the sp0 cells at 100M steps
    python scripts/run_grid.py --stage splongbr --jobs 2 --shard 0/4 # best responses along the splong lineages
    python scripts/run_grid.py --stage spmix  --jobs 2 --shard 0/4   # Phase 2, S2a: mixed-alpha read-out of snapshots
    python scripts/run_grid.py --stage spleague --jobs 2 --shard 0/4 # Phase 2, S2b: shared league
    python scripts/run_grid.py --stage spdivbr --jobs 2 --shard 0/4  # four attackers on sp0, spmix, spleague finals

Each phase in the spec starts only after the previous gate passes. This script refuses to
start the main grid until runs/GATES.json records gates 1 to 3 as passed. Use --dry-run to
see the plan.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# figgie.rules builds jnp arrays at import. Without this, the launcher itself would initialise
# the GPU with JAX's default 75% preallocation and starve the jobs it starts.
_CHILD_JAX_PLATFORMS = os.environ.get("JAX_PLATFORMS")
os.environ["JAX_PLATFORMS"] = "cpu"

from figgie import grid  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
# Extra attackers per target; the spec's attacker (softmax, BC start) is stage "br".
BR2_ATTACKERS = {"softmax2": [], "entmax15": ["--arm", "entmax15"], "warm": ["--warm"]}
BR2_SEED_OFFSET = 1000  # So "softmax2" is a second seed of the spec's attacker, not a rerun.


def best_lambdas(runs_dir: Path) -> dict:
    """Best lambda per arm: highest median final return against the fixed pool at P = 30."""
    scores: dict = {}
    for run in grid.lambda_sweep():
        final = runs_dir / run.name / "final.json"
        if final.exists():
            scores.setdefault(run.arm, {}).setdefault(run.lam, []).append(json.loads(final.read_text())["pool"]["profit"])
    return {arm: max(by, key=lambda lam: sum(by[lam]) / len(by[lam])) for arm, by in scores.items()}


def jobs_for(stage, runs_dir: Path, best, shard=(0, 1)):
    if stage == "lambda":
        runs = grid.lambda_sweep()
    elif stage == "h5":
        runs = grid.h5_runs(best)
    elif stage == "trunc":
        runs = grid.trunc_runs()
    elif stage == "lamx":
        runs = grid.lambda_cross_runs()
    elif stage == "margin":
        runs = grid.margin_runs()
    elif stage == "margin2":
        runs = grid.margin2_runs(all_sizes=True)
    elif stage == "sp0":
        runs = grid.sp0_runs(best)
    elif stage == "sp1":
        runs = grid.sp1_jobs(best)
    elif stage == "splong":
        runs = grid.splong_runs(best)
    elif stage == "splongbr":
        runs = grid.splongbr_jobs(best)
    elif stage in grid.SPDIV_STAGES:
        runs = grid.spdiv_runs(stage, best)
        league = grid.league_paths(runs_dir)
        missing = [str(p) for p in league if not p.exists()]
        if stage == "spleague" and missing:
            sys.exit(f"League members missing: {missing}")
    elif stage == "spdivbr":
        targets = grid.sp0_runs(best) + [r for s in grid.SPDIV_STAGES for r in grid.spdiv_runs(s, best)]
        runs = [(r, attacker) for r in targets for attacker in ("br", *BR2_ATTACKERS)]
    elif stage == "br2":
        fix = {e.name for e in grid.R.FIX_ARM_SIZES}
        runs = [r for r in grid.main_grid(best) if r.arm in grid.HEAD_ARMS and r.env.name in fix] + grid.lambda_cross_runs() + grid.margin_runs() + grid.margin2_runs()
        runs = [(r, attacker) for r in runs for attacker in BR2_ATTACKERS]
    else:
        runs = grid.main_grid(best)
    if stage in ("eval", "br"):
        # The extra arm joins evaluation once trained; listed after the main grid so the
        # main grid's shard assignment does not change.
        extra = [r for r in grid.trunc_runs() if (runs_dir / r.name / "final.pkl").exists()]
        runs = runs + extra
    jobs = []
    # Sharded on the full list, so a run keeps its shard when the grid is resumed.
    for i, run in enumerate(runs):
        if i % shard[1] != shard[0]:
            continue
        if stage in ("sp1", "splongbr"):
            run, point, attacker = run
            d = runs_dir / run.name
            out = d / "sp1" / point / attacker
            if not (d / f"{point}.pkl").exists() or (out / "best_response.json").exists():
                continue
            # Seeds as in stages br and br2, so each attacker matches its first-milestone twin.
            extra = ["--warm", "--seed", str(run.seed + BR2_SEED_OFFSET)] if attacker == "warm" else ["--seed", str(run.seed)]
            jobs.append((f"{run.name}/sp1/{point}/{attacker}", [
                PY, str(ROOT / "scripts/best_response.py"), "--target", str(d), "--checkpoint", f"{point}.pkl",
                "--out", str(out), *extra]))
            continue
        if stage == "spdivbr":
            # Same attackers, seeds and directories as stages br and br2, so exploitability.py reads them.
            run, attacker = run
            d = runs_dir / run.name
            out = d / ("br" if attacker == "br" else f"br_{attacker}")
            if not (d / "final.pkl").exists() or (out / "best_response.json").exists():
                continue
            extra = ["--seed", str(run.seed)] if attacker == "br" else [*BR2_ATTACKERS[attacker], "--seed", str(run.seed + BR2_SEED_OFFSET)]
            jobs.append((f"{run.name}/{out.name}", [
                PY, str(ROOT / "scripts/best_response.py"), "--target", str(d), "--out", str(out), *extra]))
            continue
        if stage == "br2":
            run, attacker = run
            d = runs_dir / run.name
            if not (d / "final.pkl").exists() or (d / f"br_{attacker}" / "best_response.json").exists():
                continue  # lamx targets join once they are trained.
            jobs.append((f"{run.name}/br_{attacker}", [
                PY, str(ROOT / "scripts/best_response.py"), "--target", str(d), "--out", str(d / f"br_{attacker}"),
                *BR2_ATTACKERS[attacker], "--seed", str(run.seed + BR2_SEED_OFFSET)]))
            continue
        d = runs_dir / run.name
        if stage in ("lambda", "main", "h5", "trunc", "lamx", "margin", "margin2", "sp0", "splong", *grid.SPDIV_STAGES):
            done = d / "final.json"
            cmd = [PY, str(ROOT / "scripts/train.py"), "--arm", run.arm, "--prices", str(run.env.num_prices),
                   "--decoys", str(run.env.num_decoys), "--lambda", str(run.lam), "--seed", str(run.seed), "--out", str(d)]
            if stage == "h5":
                cmd.append("--swap")
            if stage in ("margin", "margin2"):
                cmd += ["--bc-margin", str(grid.BC_MARGIN), "--bc-margin-scope", "all" if stage == "margin" else "undemonstrated"]
            if stage in ("sp0", "splong", *grid.SPDIV_STAGES):
                cmd += ["--checkpoint-every", str(grid.SP0_CHECKPOINT_EVERY)]
            if stage == "spmix":
                cmd += ["--snapshot-alphas", *map(str, grid.SNAPSHOT_ALPHAS)]
            if stage == "spleague":
                cmd += ["--league-frac", str(grid.LEAGUE_FRAC), "--league", *map(str, league)]
            if stage == "splong":
                cmd += ["--steps", str(grid.SPLONG_STEPS)]
        elif stage == "eval":
            done = d / "eval.json"
            cmd = [PY, str(ROOT / "scripts/evaluate_run.py"), str(d)]
        elif stage == "br":
            done = d / "br" / "best_response.json"
            cmd = [PY, str(ROOT / "scripts/best_response.py"), "--target", str(d), "--out", str(d / "br"), "--seed", str(run.seed)]
        else:
            raise ValueError(stage)
        if not done.exists():
            jobs.append((run.name, cmd))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["lambda", "main", "h5", "trunc", "eval", "br", "lamx", "margin", "margin2", "br2", "sp0", "sp1", "splong", "splongbr", "spmix", "spleague", "spdivbr"], required=True)
    ap.add_argument("--jobs", type=int, default=1, help="Concurrent runs in this session.")
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th job, starting at i.")
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ignore-gates", action="store_true")
    args = ap.parse_args()
    runs_dir = Path(args.runs_dir)
    shard = tuple(int(x) for x in args.shard.split("/"))

    if args.stage != "lambda" and not args.ignore_gates and not args.dry_run:
        gates_file = runs_dir / "GATES.json"
        gates = json.loads(gates_file.read_text()) if gates_file.exists() else {}
        needed = {"main": ["1", "2", "3"], "h5": ["1", "2", "3"], "trunc": ["1", "2", "3"], "eval": ["1", "2", "3", "4"], "br": ["1", "2", "3", "4"],
                  "lamx": ["1", "2", "3"], "margin": ["1", "2", "3"], "margin2": ["1", "2", "3"], "br2": ["1", "2", "3", "4"],
                  "sp0": ["1", "2", "3", "4"], "sp1": ["1", "2", "3", "4", "S1"],
                  "splong": ["1", "2", "3", "4", "S1"], "splongbr": ["1", "2", "3", "4", "S1"],
                  "spmix": ["1", "2", "3", "4", "S1", "S2"], "spleague": ["1", "2", "3", "4", "S1", "S2"],
                  "spdivbr": ["1", "2", "3", "4", "S1", "S2"]}[args.stage]
        missing = [g for g in needed if not gates.get(g)]
        if missing:
            sys.exit(f"Gates {missing} are not recorded as passed in {gates_file}.")

    best = best_lambdas(runs_dir)
    if args.stage in ("main", "h5"):
        print(f"lambda per arm: {best or 'none yet, using the default'}")
    jobs = jobs_for(args.stage, runs_dir, best, shard)
    print(f"{args.stage}: {len(jobs)} jobs to run")
    if args.dry_run:
        for name, _ in jobs:
            print(" ", name)
        return

    slots = range(args.jobs)
    running: dict = {}
    failed = []
    while jobs or running:
        for slot in list(running):
            proc, name, log = running[slot]
            if proc.poll() is not None:
                log.close()
                print(f"{'done' if proc.returncode == 0 else 'FAILED'}: {name}", flush=True)
                if proc.returncode != 0:
                    failed.append(name)
                del running[slot]
        for i in slots:
            if jobs and i not in running:
                name, cmd = jobs.pop(0)
                logfile = runs_dir / name / f"{args.stage}.log"
                logfile.parent.mkdir(parents=True, exist_ok=True)
                log = open(logfile, "a")
                env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}  # Lets --jobs share a GPU.
                env.pop("JAX_PLATFORMS")
                if _CHILD_JAX_PLATFORMS is not None:
                    env["JAX_PLATFORMS"] = _CHILD_JAX_PLATFORMS
                running[i] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), name, log)
                print(f"start: {name}", flush=True)
        time.sleep(5)
    print(f"finished; {len(failed)} failed: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
