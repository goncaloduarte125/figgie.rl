#!/usr/bin/env python
"""Phase 1 throughput gate: env steps per second on one GPU, at each action-space size.

Spec target: at least 1e5 env steps/s with 4,096 parallel games. One env step is one game
tick (240 per game), which is how the spec's budget counts them. Reported for the bare env
with uniform-random legal actions, and with all the Bayesian bot's work included.
"""
import argparse
import time

import jax
import jax.numpy as jnp

from figgie import bots, env as E
from figgie import rules as R


def measure(cfg, games, ticks, with_bots):
    def tick(carry, _):
        s, out, key = carry
        key, k1, k2 = jax.random.split(key, 3)
        if with_bots:
            acts = jax.vmap(bots.all_bot_actions, (None, 0, 0, 0))(cfg, jax.random.split(k1, games), s, out)
            actions = acts[:, bots.BAYESIAN]
        else:
            g = jax.random.gumbel(k2, out.mask.shape)
            actions = jnp.argmax(jnp.where(out.mask, g, -jnp.inf), axis=-1)
        s, out, _, _, _ = jax.vmap(E.step, (None, 0, 0))(cfg, s, actions)
        return (s, out, key), None

    @jax.jit
    def run(key):
        s, out = jax.vmap(E.reset, (None, 0))(cfg, jax.random.split(key, games))
        (s, _, _), _ = jax.lax.scan(tick, (s, out, key), None, length=ticks)
        return s.cash.sum()

    run(jax.random.PRNGKey(0)).block_until_ready()  # Compile.
    t = time.perf_counter()
    run(jax.random.PRNGKey(1)).block_until_ready()
    return games * ticks / (time.perf_counter() - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=4096)
    ap.add_argument("--ticks", type=int, default=240)
    args = ap.parse_args()
    print(f"device: {jax.devices()[0]}")
    print(f"{'size':14s}{'|A|':>7s}{'random legal':>15s}{'with all bots':>15s}   (env steps/s)")
    for cfg in R.ALL_SIZES:
        a = measure(cfg, args.games, args.ticks, False)
        b = measure(cfg, args.games, args.ticks, True)
        print(f"{cfg.name:14s}{cfg.num_actions:7d}{a:15,.0f}{b:15,.0f}")


if __name__ == "__main__":
    main()
