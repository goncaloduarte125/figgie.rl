#!/usr/bin/env python
"""H4: train a PPO best response against 3 frozen copies of a policy.

--target-bot 3 trains against 3 x MarketMaker instead, which is the Phase 5 control.
The result is chips per game at the end of training, over 10,000 games.

A best response is only a lower bound on exploitability, so more than one attacker is run
and the highest is reported (scripts/exploitability.py):
  default          softmax head, BC start (the spec's attacker)
  --arm entmax15   a sparse-head attacker, BC start
  --warm           the target's own head and weights as the start. Copying the target
                   breaks even, so this attacker cannot do worse than $0 except by noise.
"""
import argparse
import json
from pathlib import Path

import jax

from figgie import bots, match as M
from figgie.config import TrainConfig
from figgie.entmax import ARMS, HeadConfig
from figgie.ppo import load_checkpoint, train
from figgie.rules import EnvConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", help="Target run dir (holds final.pkl).")
    ap.add_argument("--target-bot", type=int, default=None, help="Bot id: the fixed control.")
    ap.add_argument("--checkpoint", default="final.pkl")
    ap.add_argument("--prices", type=int, default=30)
    ap.add_argument("--decoys", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--games", type=int, default=10_000)
    ap.add_argument("--arm", default="softmax", choices=sorted(ARMS), help="The attacker's head.")
    ap.add_argument("--warm", action="store_true", help="Start from the target's head and weights; overrides --arm.")
    ap.add_argument("--critic-warmup", type=int, default=10, help="With --warm: updates that train only the critic.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)

    if args.target_bot is not None:
        env = EnvConfig(args.prices, args.decoys)
        cfg = TrainConfig(env=env, head=ARMS["softmax"], seed=args.seed, total_steps=args.steps, swap_at_frac=None)
        state, _, _ = train(cfg, str(out), fixed_bots=(args.target_bot,) * 3)
        seats = (cfg.head, args.target_bot, args.target_bot, args.target_bot)
        res = M.play(env, seats, jax.random.PRNGKey(args.seed + 1), args.games, {0: state["actor"]}, {0: 1.0})
    else:
        ck = load_checkpoint(Path(args.target) / args.checkpoint)
        env = EnvConfig(**ck["config"]["env"])
        target_head = HeadConfig(**ck["config"]["head"])
        opp = {"params": ck["params"], "alpha": ck["alpha"], "head": target_head}
        if args.warm:
            # A constant-alpha head with the target's final alpha (matters for the anneal arm).
            head = target_head._replace(alpha_start=ck["alpha"], alpha_end=ck["alpha"])
            cfg = TrainConfig(env=env, head=head, entropy_coef=ck["config"]["entropy_coef"], seed=args.seed,
                              total_steps=args.steps, swap_at_frac=None)
            state, _, _ = train(cfg, str(out), fixed_opponent=opp, init_actor=ck["params"], critic_warmup=args.critic_warmup)
        else:
            cfg = TrainConfig(env=env, head=ARMS[args.arm], seed=args.seed, total_steps=args.steps, swap_at_frac=None)
            state, _, _ = train(cfg, str(out), fixed_opponent=opp)
        seats = (cfg.head, target_head, target_head, target_head)
        params = {0: state["actor"], 1: ck["params"], 2: ck["params"], 3: ck["params"]}
        alphas = {0: cfg.head.alpha_at(1.0), 1: ck["alpha"], 2: ck["alpha"], 3: ck["alpha"]}
        res = M.play(env, seats, jax.random.PRNGKey(args.seed + 1), args.games, params, alphas)

    summary = res.summary(0)
    summary["attacker"] = "warm" if args.warm else args.arm
    summary["burned"] = float(res.burned.mean())
    (out / "best_response.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
