#!/usr/bin/env python
"""Phase 1 acceptance test: the 4-way heuristic tournament, one bot of each type in fixed seats.

The CS224R report's tournament also seats a Random agent, so its profits and win rates are not
a like-for-like target for this one.
"""
import argparse
import json

import jax
import numpy as np

from figgie import bots, match
from figgie.rules import EnvConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--large-games", type=int, default=20000)
    ap.add_argument("--prices", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    env = EnvConfig(num_prices=args.prices)
    seats = (bots.BAYESIAN, bots.FAIRVALUE, bots.MARKETMAKER, bots.CONSERVATIVE)
    rows = {}
    for label, n in (("protocol", args.games), ("large", args.large_games)):
        res = match.play(env, seats, jax.random.PRNGKey(args.seed), n)
        print(f"\n{label}: {n} games, P={args.prices}")
        print(f"{'bot':14s}{'profit':>9s}{'±se':>7s}{'win':>7s}{'lifts':>7s}{'hits':>7s}{'accept':>8s}")
        for i, seat in enumerate(seats):
            name = bots.BOT_NAMES[seat]
            r = res.summary(i)
            print(
                f"{name:14s}{r['profit']:+9.2f}{r['profit_se']:7.2f}{r['win_rate']:7.1%}"
                f"{r['lifts']:7.2f}{r['hits']:7.2f}{r['acceptance']:8.1%}"
            )
            rows[f"{label}/{name}"] = r
        total = res.wealth.sum(axis=1)
        print(f"wealth conservation: min {total.min():.3f} max {total.max():.3f} (expect 1400)")
        print(f"trades per game: {(res.n_lift + res.n_hit).sum(axis=1).mean():.1f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
