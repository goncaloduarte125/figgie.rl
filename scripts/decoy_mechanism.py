#!/usr/bin/env python
"""Why do decoys enter the support in the first PPO updates? Replays the start of a run.

Runs BC and then the first `--updates` PPO updates exactly as `ppo.train` does (same seed
split, so it reproduces the start of the matching main-grid run). Before each update it
measures, on the rollout just collected:

  decoy mass, decoy support, burn    what the policy does
  top - decoy logit gap              median gap between the best logit and a decoy logit
  margin (sparse heads)              tau - decoy logit for decoys outside the support:
                                     how far the threshold must fall before they enter
  push on decoy mass, per loss term  -<grad m, grad L_term>, with m the mean decoy mass and
                                     the gradients taken in logit space. Positive means a
                                     gradient step on that term alone raises decoy mass.
                                     Split into the part acting through the decoys' own
                                     logits and the part acting through the real actions'
                                     logits (which moves tau).

The two terms are the clipped policy-gradient surrogate and the entropy bonus, weighted
as in the PPO loss. The pool is empty for the first 50 updates, so all opponents here
are heuristic bots, as in training.

    python scripts/decoy_mechanism.py --arm entmax15 --decoys 1680 --seed 1
    python scripts/decoy_mechanism.py --arm softmax  --decoys 1680 --seed 1
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from figgie import bc as BC, entmax, ppo
from figgie import rules as R
from figgie.config import TrainConfig
from figgie.entmax import ARMS
from figgie.networks import Actor, Critic, zero_hidden
from figgie.rules import EnvConfig


def make_diagnostics(cfg: TrainConfig, sample: int):
    env, head = cfg.env, cfg.head
    actor = Actor(env.num_actions)
    first_decoy = env.num_real_actions
    is_decoy = jnp.arange(env.num_actions) >= first_decoy
    sparse = head.mode != "softmax"

    @jax.jit
    def diagnose(params, traj: ppo.Transition, adv, alpha, key):
        flat = lambda x: x.reshape(-1, *x.shape[2:])
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        idx = jax.random.choice(key, adv.size, (sample,), replace=False)
        obs, mask, hidden = flat(traj.obs)[idx], flat(traj.mask)[idx], flat(traj.hidden)[idx]
        action, old_prob, adv_s = flat(traj.action)[idx], flat(traj.prob)[idx], flat(adv)[idx]
        _, logits = actor.apply(params, hidden, obs)

        def probs(theta):
            return entmax.policy_probs(head, theta, mask, alpha)

        def decoy_mass(theta):
            return probs(theta)[:, first_decoy:].sum(-1).mean()

        def pg_loss(theta):
            ratio = jnp.take_along_axis(probs(theta), action[:, None], axis=1)[:, 0] / old_prob
            return -jnp.minimum(ratio * adv_s, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv_s).mean()

        def entropy_loss(theta):
            return -cfg.entropy_coef * entmax.tsallis_entropy(probs(theta), alpha).mean()

        g_mass = jax.grad(decoy_mass)(logits)
        out = {}
        for name, fn in (("pg", pg_loss), ("entropy", entropy_loss)):
            g = jax.grad(fn)(logits)
            push = -(g_mass * g)
            out[f"push_{name}_via_decoy_logits"] = jnp.where(is_decoy, push, 0.0).sum()
            out[f"push_{name}_via_real_logits"] = jnp.where(is_decoy, 0.0, push).sum()

        p = probs(logits)
        legal_decoy = mask & is_decoy
        top = jnp.where(mask, logits, -jnp.inf).max(-1, keepdims=True)
        gap = jnp.where(legal_decoy, top - logits, jnp.nan)
        out["gap_top_decoy_median"] = jnp.nanmedian(gap)
        out["decoy_mass"] = p[:, first_decoy:].sum(-1).mean()
        out["decoy_support"] = (p[:, first_decoy:] > 0).sum(-1).mean()
        out["decoy_prob_each"] = jnp.where(legal_decoy, p, 0.0).sum() / jnp.maximum(legal_decoy.sum(), 1)
        sampled_decoy = action >= first_decoy
        out["sampled_decoy_frac"] = sampled_decoy.mean()
        out["sampled_decoy_adv"] = jnp.where(sampled_decoy, adv_s, 0.0).sum() / jnp.maximum(sampled_decoy.sum(), 1)
        if sparse:
            # On the support, p = [(alpha - 1)(theta - tau)]^(1 / (alpha - 1)); read tau off the top action.
            am1 = alpha - 1.0
            tau = top - p.max(-1, keepdims=True) ** am1 / am1
            margin = jnp.where(legal_decoy & (p == 0), tau - logits, jnp.nan)
            out["margin_median"] = jnp.nanmedian(margin)
            out["margin_p10"] = jnp.nanpercentile(margin, 10)
            out["margin_under_0.1"] = jnp.nanmean(jnp.where(jnp.isnan(margin), jnp.nan, margin < 0.1))
            out["support_width"] = (top - tau).mean()
        return out

    return diagnose


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), default="entmax15")
    ap.add_argument("--prices", type=int, default=30)
    ap.add_argument("--decoys", type=int, default=1680)
    ap.add_argument("--lambda", dest="lam", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=20)
    ap.add_argument("--num-envs", type=int, default=TrainConfig.num_envs, help="Below 1,024 this is no longer the main-grid run.")
    ap.add_argument("--bc-margin", type=float, default=0.0, help="Replay a run trained with train.py --bc-margin.")
    ap.add_argument("--bc-margin-scope", choices=["undemonstrated", "all"], default="undemonstrated")
    ap.add_argument("--bc-games", type=int, default=TrainConfig.bc_games)
    ap.add_argument("--sample", type=int, default=8192, help="States per update used for the gradient diagnostics.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = TrainConfig(env=EnvConfig(args.prices, args.decoys), head=ARMS[args.arm], entropy_coef=args.lam,
                      seed=args.seed, num_envs=args.num_envs, bc_games=args.bc_games, bc_margin=args.bc_margin,
                      bc_margin_scope=args.bc_margin_scope)
    env, head = cfg.env, cfg.head
    out = Path(args.out) if args.out else Path("runs/deep/mechanism") / (
        f"{env.name}_{args.arm}_lam{args.lam:g}_seed{args.seed}" + (f"_margin{args.bc_margin:g}{'all' if args.bc_margin_scope == 'all' else ''}" if args.bc_margin else "") + ".json")

    # The same key split and construction as ppo.train.
    key = jax.random.PRNGKey(cfg.seed)
    key, k_actor, k_critic, k_bc, k_carry = jax.random.split(key, 5)
    actor, critic = Actor(env.num_actions), Critic()
    actor_params = actor.init(k_actor, zero_hidden(1), jnp.zeros((1, R.OBS_DIM)))
    critic_params = critic.init(k_critic, jnp.zeros((1, ppo.CRITIC_INPUT)))
    bc_history = []
    if cfg.bc_games > 0:
        actor_params, bc_history = BC.pretrain(cfg, actor_params, k_bc)
        print(f"BC: {bc_history[-1]}", flush=True)
    grad_steps = cfg.num_updates * cfg.epochs * cfg.minibatches
    optimizer = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm),
                            optax.adam(optax.linear_schedule(cfg.lr, 0.0, grad_steps), eps=1e-5))
    train_state = {"actor": actor_params, "critic": critic_params}
    opt_state = optimizer.init(train_state)
    pool = ppo._new_pool(cfg, actor_params)
    heuristic_frac = jnp.asarray(cfg.heuristic_frac, jnp.float32)
    rollout, update = ppo.make_rollout(cfg, head), ppo.make_update(cfg, optimizer)
    diagnose = make_diagnostics(cfg, min(args.sample, cfg.num_envs * cfg.rollout))
    carry = ppo.init_carry(cfg, k_carry, pool, heuristic_frac, ppo.UNIFORM_ZOO)
    alpha = jnp.asarray(head.alpha_at(0.0), jnp.float32)  # Constant over these few updates, anneal arm included.

    rows = []
    for u in range(args.updates):
        key, k_roll, k_update = jax.random.split(key, 3)
        carry, traj, stats, last_value = rollout(carry, k_roll, train_state["actor"], train_state["critic"], pool,
                                                 alpha, heuristic_frac, ppo.UNIFORM_ZOO)
        adv, ret = ppo.compute_gae(cfg, traj, last_value)
        d = {k: float(v) for k, v in diagnose(train_state["actor"], traj, adv, alpha, jax.random.fold_in(k_update, 1)).items()}
        episodes = max(int(stats["episodes"].sum()), 1)
        row = {"update": u, "support": float(stats["support"].mean()), "top_prob": float(stats["top_prob"].mean()),
               "entropy": float(stats["entropy"].mean()), "burned_per_game": float(stats["burned"].sum()) / episodes,
               "adv_std_dollars": float(adv.std() / cfg.reward_scale), **d}
        rows.append(row)
        margin = f" margin {row['margin_median']:.3f} (p10 {row['margin_p10']:.3f})" if "margin_median" in row else ""
        print(f"u={u:2d} supp {row['support']:6.1f} top {row['top_prob']:.2f} decoy mass {row['decoy_mass']:.4f} "
              f"decoys in {row['decoy_support']:6.1f} gap {row['gap_top_decoy_median']:.2f}{margin} | push on decoy mass: "
              f"pg {row['push_pg_via_decoy_logits']:+.2e} (own) {row['push_pg_via_real_logits']:+.2e} (tau); "
              f"entropy {row['push_entropy_via_decoy_logits']:+.2e} (own) {row['push_entropy_via_real_logits']:+.2e} (tau) | "
              f"sampled decoys {100 * row['sampled_decoy_frac']:.2f}% adv {row['sampled_decoy_adv']:+.2f}", flush=True)
        train_state, opt_state, _ = update(train_state, opt_state, traj, adv, ret, k_update, alpha,
                                           jnp.asarray(cfg.entropy_coef, jnp.float32))

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": cfg.to_dict(), "bc": bc_history, "rows": rows}, indent=2))
    print(f"File: {out}")


if __name__ == "__main__":
    main()
