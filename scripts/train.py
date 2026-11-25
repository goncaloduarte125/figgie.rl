#!/usr/bin/env python
"""Train one run. Example: python scripts/train.py --arm softmax --prices 30 --seed 0 --out runs/x"""
import argparse

from figgie.config import TrainConfig
from figgie.entmax import ARMS
from figgie.match import FIXED_POOL
from figgie.ppo import train
from figgie.rules import EnvConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), default="softmax")
    ap.add_argument("--prices", type=int, default=30)
    ap.add_argument("--decoys", type=int, default=0)
    ap.add_argument("--lambda", dest="lam", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=50_000_000)
    ap.add_argument("--swap", action="store_true", help="H5 runs only: swap the opponent pool at 60%%.")
    ap.add_argument("--no-bc", action="store_true")
    ap.add_argument("--bc-lift-weight", type=float, default=15.0)
    ap.add_argument("--bc-margin", type=float, default=0.0,
                    help="Sparse heads: BC pushes excluded actions this many logits below the support threshold.")
    ap.add_argument("--bc-margin-scope", choices=["undemonstrated", "all"], default="undemonstrated",
                    help="Which excluded actions the margin applies to; 'all' is the first version, which failed.")
    ap.add_argument("--bc-batch", type=int, default=TrainConfig.bc_batch, help="Games per BC gradient step.")
    ap.add_argument("--heuristic-frac", type=float, default=0.3, help="Share of opponent seats that are heuristic bots.")
    ap.add_argument("--fixed-pool", action="store_true", help="Diagnostic: train only against FV, Bayesian and MarketMaker.")
    ap.add_argument("--checkpoint-every", type=int, default=0,
                    help="Save ck_NNNN.pkl every N-th pool snapshot (0 = off); 1 saves every pool member.")
    ap.add_argument("--league", nargs="*", default=[], help="Phase 2: final.pkl paths of the frozen league.")
    ap.add_argument("--league-frac", type=float, default=0.35, help="Share of opponent seats that play the league.")
    ap.add_argument("--snapshot-alphas", type=float, nargs="*", default=[],
                    help="Phase 2: read each snapshot out at an alpha drawn from these (subset of 1 1.5 2).")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = TrainConfig(
        env=EnvConfig(args.prices, args.decoys),
        head=ARMS[args.arm],
        entropy_coef=args.lam,
        seed=args.seed,
        total_steps=args.steps,
        swap_at_frac=0.6 if args.swap else None,
        bc_lift_weight=args.bc_lift_weight,
        bc_batch=args.bc_batch,
        bc_margin=args.bc_margin,
        bc_margin_scope=args.bc_margin_scope,
        heuristic_frac=args.heuristic_frac,
        checkpoint_every=args.checkpoint_every,
        league=tuple(args.league),
        league_frac=args.league_frac,
        snapshot_alphas=tuple(args.snapshot_alphas),
    )
    train(cfg, args.out, use_bc=not args.no_bc, fixed_bots=FIXED_POOL if args.fixed_pool else None)


if __name__ == "__main__":
    main()
