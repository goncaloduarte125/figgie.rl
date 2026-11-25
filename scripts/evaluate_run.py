#!/usr/bin/env python
"""Phase 5 for one finished run: return, bands, leakage and behaviour. Writes eval.json."""
import argparse
import json
from pathlib import Path

import jax

from figgie import match as M, metrics
from figgie.entmax import HeadConfig
from figgie.ppo import load_checkpoint
from figgie.rules import EnvConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--checkpoint", default="final.pkl", help="final.pkl, or preswap.pkl for the pre-swap policy.")
    ap.add_argument("--return-games", type=int, default=10_000)
    ap.add_argument("--probe-games", type=int, default=50_000)
    ap.add_argument("--band-games", type=int, default=256)
    ap.add_argument("--skip-leakage", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run = Path(args.run_dir)
    ck = load_checkpoint(run / args.checkpoint)
    env = EnvConfig(**ck["config"]["env"])
    head = HeadConfig(**ck["config"]["head"])
    params, alpha = ck["params"], ck["alpha"]
    keys = jax.random.split(jax.random.PRNGKey(args.seed), 5)

    result = {
        "checkpoint": args.checkpoint,
        "pool": M.evaluate_policy(env, head, params, alpha, keys[0], args.return_games, M.FIXED_POOL),
        "bayes3": M.evaluate_policy(env, head, params, alpha, keys[1], args.return_games, M.ALL_BAYES),
        "band": metrics.value_band(env, head, params, alpha, keys[2], n_games=args.band_games),
        "behaviour": metrics.behaviour(env, head, params, alpha, keys[3]),
    }
    if not args.skip_leakage:
        data = metrics.collect_quote_history(env, (head, *M.FIXED_POOL), keys[4], args.probe_games, {0: params}, {0: alpha})
        result["leakage"] = metrics.leakage(data, keys[4])
    name = "eval.json" if args.checkpoint == "final.pkl" else f"eval_{Path(args.checkpoint).stem}.json"
    (run / name).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("pool", "bayes3")}, indent=2))


if __name__ == "__main__":
    main()
