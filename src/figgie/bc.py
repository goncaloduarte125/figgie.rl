"""Behaviour-cloning warm start from the Bayesian bot, with the Fenchel-Young loss.

For the softmax arm this is exactly cross-entropy; for sparse arms it stays defined when
the expert's action has zero probability. Lift transitions keep CS224R's 15x weight; only
its lift *reward bonus* is dropped, as the spec says.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import optax

from . import bots, entmax, env as E
from . import rules as R
from .config import TrainConfig
from .networks import Actor, zero_hidden


def collect(cfg: TrainConfig, key):
    """Bayesian at seat 0 against a random mix of the five baselines. Illegal actions become no_op."""
    env = cfg.env
    n = cfg.bc_games
    k_reset, k_opp, k_play = jax.random.split(key, 3)
    zoo = jnp.asarray(bots.ZOO)
    kinds = zoo[jax.random.randint(k_opp, (n, 3), 0, len(bots.ZOO))]
    games = jnp.arange(n)[:, None]

    @jax.jit
    def run():
        def tick(carry, _):
            s, out, key = carry
            key, sub = jax.random.split(key)
            acts = jax.vmap(bots.all_bot_actions, (None, 0, 0, 0))(env, jax.random.split(sub, n), s, out)
            expert = acts[:, bots.BAYESIAN, 0]
            legal = jnp.take_along_axis(out.mask[:, 0], expert[:, None], axis=1)[:, 0]
            expert = jnp.where(legal, expert, 0)
            opp = acts[games, kinds, jnp.arange(1, 4)[None, :]]
            actions = jnp.concatenate([expert[:, None], opp], axis=1)
            s2, out2, _, _, _ = jax.vmap(E.step, (None, 0, 0))(env, s, actions)
            return (s2, out2, key), (out.obs[:, 0], out.mask[:, 0], expert)

        s, out = jax.vmap(E.reset, (None, 0))(env, jax.random.split(k_reset, n))
        _, traj = jax.lax.scan(tick, (s, out, k_play), None, length=R.NUM_TICKS)
        return traj  # Each leaf is [T, games, ...].

    return run()


def pretrain(cfg: TrainConfig, actor_params, key, data=None):
    """Returns (params, per-epoch metrics). Uses alpha at the start of training."""
    env = cfg.env
    head = cfg.head
    alpha = jnp.asarray(head.alpha_at(0.0), jnp.float32)
    actor = Actor(env.num_actions)
    k_data, k_shuffle = jax.random.split(key)
    obs, mask, target = collect(cfg, k_data) if data is None else data
    lifts = (target >= R.act_lift(env, 0)) & (target < R.act_lift(env, 0) + 4)
    weight = jnp.where(lifts, cfg.bc_lift_weight, 1.0)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(cfg.bc_lr))
    assert cfg.bc_margin_scope in ("undemonstrated", "all"), cfg.bc_margin_scope
    demonstrated = jnp.bincount(target.ravel(), length=env.num_actions) > 0
    margin_eligible = ~demonstrated if cfg.bc_margin_scope == "undemonstrated" else None

    def loss_fn(params, idx):
        o, m, y, w = obs[:, idx], mask[:, idx], target[:, idx], weight[:, idx]

        def tick(h, x):
            h, logits = actor.apply(params, h, x[0])
            loss = entmax.fenchel_young_loss(head, logits, x[1], x[2], alpha)
            if cfg.bc_margin > 0:
                loss = loss + entmax.support_margin_penalty(
                    head, logits, x[1], x[2], alpha, cfg.bc_margin, margin_eligible)
            return h, loss

        _, losses = jax.lax.scan(tick, zero_hidden(idx.shape[0]), (o, m, y))
        return (losses * w).sum() / w.sum()

    @jax.jit
    def train_step(params, opt_state, idx):
        loss, grads = jax.value_and_grad(loss_fn)(params, idx)
        updates, opt_state = opt.update(grads, opt_state)
        return optax.apply_updates(params, updates), opt_state, loss

    @jax.jit
    def lift_accuracy(params):
        def tick(h, x):
            h, logits = actor.apply(params, h, x[0])
            p = entmax.base_probs(head, logits, x[1], alpha)
            return h, jnp.argmax(p, -1)

        _, pred = jax.lax.scan(tick, zero_hidden(obs.shape[1]), (obs, mask))
        return (pred == target).mean(), ((pred == target) & lifts).sum() / jnp.maximum(lifts.sum(), 1)

    state = opt.init(actor_params)
    params = actor_params
    n = obs.shape[1]
    history = []
    for epoch in range(cfg.bc_epochs):
        k_shuffle, sub = jax.random.split(k_shuffle)
        perm = jax.random.permutation(sub, n)
        losses = []
        for start in range(0, n - cfg.bc_batch + 1, cfg.bc_batch):
            params, state, loss = train_step(params, state, perm[start : start + cfg.bc_batch])
            losses.append(loss)
        top1, lift_top1 = lift_accuracy(params)
        history.append(
            {"epoch": epoch, "loss": float(jnp.mean(jnp.stack(losses))), "top1": float(top1), "lift_top1": float(lift_top1),
             "demonstrated_actions": int(demonstrated.sum())}
        )
    return params, history
