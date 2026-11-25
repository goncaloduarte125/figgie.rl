#!/usr/bin/env python
"""Phase 5 gate: the probe catches a deliberately leaky bot; a best response exploits MarketMaker."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# Before jax is imported: module-level arrays in figgie would otherwise reserve 75% of the
# GPU in this process for the whole run, including while the best-response child trains.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402

from figgie import bots, match as M, metrics
from figgie.rules import EnvConfig


def probe_control(games, seed):
    env = EnvConfig(30)
    key = jax.random.PRNGKey(seed)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    seats = (bots.LEAKY, *M.FIXED_POOL)
    leaky = metrics.leakage(metrics.collect_quote_history(env, seats, k1, games), k2)
    # Negative control: a NoOp seat quotes nothing, so its probe should find no extra signal.
    silent = metrics.leakage(metrics.collect_quote_history(env, (bots.NOOP, *M.FIXED_POOL), k3, games), k4)
    return {"leaky": leaky, "silent": silent}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-br", action="store_true")
    ap.add_argument("--skip-probe", action="store_true", help="Only the best-response control.")
    ap.add_argument("--br-steps", type=int, default=20_000_000)
    ap.add_argument("--out", default="runs/gate5")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # The best response runs first, in a child process, before this process touches the GPU:
    # JAX here would otherwise hold its memory pool while the child trains, and the child
    # would run out of memory. The child also skips preallocation, so it can share a GPU.
    if not args.skip_br:
        env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
        subprocess.run(
            [sys.executable, str(Path(__file__).parent / "best_response.py"), "--target-bot", str(bots.MARKETMAKER),
             "--steps", str(args.br_steps), "--out", str(out / "br_marketmaker"), "--seed", str(args.seed)],
            check=True, env=env,
        )
        br = json.loads((out / "br_marketmaker" / "best_response.json").read_text())
        passed = br["profit"] - 2 * br["profit_se"] > 0
        print(f"BEST-RESPONSE GATE: {br['profit']:+.2f} ± {br['profit_se']:.2f} per game vs 3 x MarketMaker -> {'PASS' if passed else 'FAIL'}")

    if not args.skip_probe:
        probe = probe_control(args.games, args.seed)
        (out / "probe_control.json").write_text(json.dumps(probe, indent=2))
        print(json.dumps(probe, indent=2))
        hand_gap = probe["leaky"]["hand_leak"] - probe["silent"]["hand_leak"]
        probe_pass = hand_gap > 0.2
        print(f"PROBE GATE: leaky minus silent hand leak = {hand_gap:+.3f} -> {'PASS' if probe_pass else 'FAIL'}")


if __name__ == "__main__":
    main()
