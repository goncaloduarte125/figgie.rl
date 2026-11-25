"""Recurrent PPO with a privileged critic, PFSP self-play and any head in entmax.py.

Rollout layout: the learner is seat 0 of every game (the resolution order is randomised,
so seats are exchangeable). Games are split into `opp_groups` groups that start
staggered and reset together. Each group plays one frozen snapshot per episode, so all
snapshot forwards cost one pass per seat instead of the whole pool per game.
"""
from __future__ import annotations

import json
import pickle
import time
from functools import partial
from pathlib import Path
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct

from . import bc as BC
from . import bots, entmax, env as E
from . import match as M
from . import rules as R
from .config import TrainConfig
from .entmax import MIXED, PLAIN_MODES, HeadConfig, mixed_alpha_ok
from .networks import Actor, Critic, zero_hidden

CRITIC_INPUT = R.OBS_DIM + 28
ZOO = jnp.asarray(bots.ZOO)
UNIFORM_ZOO = jnp.full(len(bots.ZOO), 1.0 / len(bots.ZOO))
MARKETMAKER_ONLY = jnp.asarray([float(b == bots.MARKETMAKER) for b in bots.ZOO])
POLICY_SEAT = -1


@struct.dataclass
class Pool:
    """Frozen opponents. Params have a leading [pool_size] axis."""

    params: dict
    alphas: jnp.ndarray
    win_rate: jnp.ndarray  # EMA of the learner's win rate against each member.
    size: jnp.ndarray
    next_slot: jnp.ndarray


@struct.dataclass
class Carry:
    state: E.State
    out: E.Observation
    hidden: jnp.ndarray  # [N, H]
    opp_hidden: jnp.ndarray  # [M, n * 3, H]
    kinds: jnp.ndarray  # [N, 3]: a bot id or POLICY_SEAT
    active: jnp.ndarray  # [M]: the pool index each group is playing
    done_prev: jnp.ndarray  # [N]


@struct.dataclass
class Transition:
    obs: jnp.ndarray
    mask: jnp.ndarray
    critic_in: jnp.ndarray
    hidden: jnp.ndarray
    done_prev: jnp.ndarray
    action: jnp.ndarray
    prob: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    done: jnp.ndarray


def _new_pool(cfg: TrainConfig, actor_params, league: Optional[tuple] = None) -> Pool:
    """An empty snapshot ring of cfg.pool_size slots, then the league's frozen slots, if any.

    `size` and `next_slot` count the ring only, so snapshots never overwrite a league member.
    """
    pool = Pool(
        params=jax.tree.map(lambda x: jnp.zeros((cfg.pool_size, *x.shape), x.dtype), actor_params),
        alphas=jnp.ones(cfg.pool_size, jnp.float32),
        win_rate=jnp.full(cfg.pool_size, 0.5, jnp.float32),
        size=jnp.zeros((), jnp.int32),
        next_slot=jnp.zeros((), jnp.int32),
    )
    if league is None:
        return pool
    league_params, league_alphas = league
    return pool.replace(
        params=jax.tree.map(lambda a, b: jnp.concatenate([a, b.astype(a.dtype)]), pool.params, league_params),
        alphas=jnp.concatenate([pool.alphas, jnp.asarray(league_alphas, jnp.float32)]),
        win_rate=jnp.concatenate([pool.win_rate, jnp.full(len(league_alphas), 0.5, jnp.float32)]),
    )


def load_league(paths, env) -> tuple:
    """(params stacked on a leading member axis, alphas) for the frozen league.

    Only plain-head members: the `mixed` read-out is exact for softmax, entmax-1.5 and sparsemax
    and nothing else, so an epsilon mix, a top-p cut or an annealed alpha is refused.
    """
    cks = [load_checkpoint(p) for p in paths]
    for p, ck in zip(paths, cks):
        head = HeadConfig(**ck["config"]["head"])
        assert R.EnvConfig(**ck["config"]["env"]) == env, (p, ck["config"]["env"])
        assert head.mode in PLAIN_MODES and head.epsilon == 0 and head.top_p == 0, (p, head)
        assert mixed_alpha_ok(ck["alpha"]) and abs(ck["alpha"] - PLAIN_MODES[head.mode]) < 1e-6, (p, ck["alpha"])
    params = jax.tree.map(lambda *xs: jnp.stack([jnp.asarray(x) for x in xs]), *[ck["params"] for ck in cks])
    return params, [float(ck["alpha"]) for ck in cks]


def add_snapshot(pool: Pool, params, alpha, capacity: int) -> Pool:
    i = pool.next_slot
    return pool.replace(
        params=jax.tree.map(lambda a, b: a.at[i].set(b), pool.params, params),
        alphas=pool.alphas.at[i].set(alpha),
        win_rate=pool.win_rate.at[i].set(0.5),
        size=jnp.minimum(pool.size + 1, capacity),
        next_slot=(i + 1) % capacity,
    )


def fixed_opponent_pool(cfg: TrainConfig, actor_params, alpha) -> Pool:
    """A pool holding one frozen target, for best-response training."""
    return add_snapshot(_new_pool(cfg, actor_params), actor_params, alpha, cfg.pool_size)


def _sample_kinds(key, shape, heuristic_frac, bot_probs, pool_size, league_seat=None):
    """Bot id or POLICY_SEAT per opponent seat.

    `league_seat` ([N, 1] bool, optional) marks games whose group plays a league member; those
    may take policy seats before the ring holds any snapshot.
    """
    k_seat, k_bot = jax.random.split(key)
    # With an empty pool, every opponent seat has to be a heuristic.
    has_opponent = pool_size > 0 if league_seat is None else (pool_size > 0) | league_seat
    frac = jnp.where(has_opponent, heuristic_frac, 1.0)
    use_bot = jax.random.uniform(k_seat, shape) < frac
    bot = ZOO[jax.random.categorical(k_bot, jnp.log(bot_probs + 1e-12), shape=shape)]
    return jnp.where(use_bot, bot, POLICY_SEAT)


def _sample_active(key, n, pool: Pool, q, ring: Optional[int] = None, league_prob: float = 0.0):
    """Pool index per group: PFSP over the ring's filled slots, or, with probability
    `league_prob`, a league member (slots `ring` onward) drawn uniformly.

    League members are not PFSP-weighted, so every learner faces the same league distribution.
    """
    valid = jnp.arange(pool.win_rate.shape[0]) < jnp.maximum(pool.size, 1)
    weights = jnp.maximum(1.0 - pool.win_rate, 1e-3) ** q
    logits = jnp.where(valid, jnp.log(weights), -jnp.inf)
    if league_prob <= 0.0:
        return jax.random.categorical(key, logits, shape=(n,))  # Same draws as before the league.
    k_own, k_league, k_pick = jax.random.split(key, 3)
    own = jax.random.categorical(k_own, logits, shape=(n,))
    league = jax.random.randint(k_league, (n,), ring, pool.win_rate.shape[0])
    return jnp.where(jax.random.uniform(k_pick, (n,)) < league_prob, league, own)


def _league_prob(cfg: TrainConfig) -> float:
    """Chance that a group of opponent seats plays a league member rather than a snapshot."""
    return cfg.league_frac / (1.0 - cfg.heuristic_frac) if cfg.league else 0.0


def init_carry(cfg: TrainConfig, key, pool: Pool, heuristic_frac, bot_probs) -> Carry:
    env = cfg.env
    N, G = cfg.num_envs, cfg.opp_groups
    n = N // G
    k_reset, k_kinds, k_active = jax.random.split(key, 3)
    s, out = jax.vmap(E.reset, (None, 0))(env, jax.random.split(k_reset, N))
    # Stagger groups through the episode so that a rollout sees every phase of the game.
    group = jnp.arange(N) // n
    s = s.replace(tick=(group * R.NUM_TICKS // G).astype(s.tick.dtype))
    out = jax.vmap(E.observe, (None, 0))(env, s)
    active = _sample_active(k_active, G, pool, cfg.pfsp_q, cfg.pool_size, _league_prob(cfg))
    league_seat = (active >= cfg.pool_size)[group][:, None] if cfg.league else None
    return Carry(
        state=s,
        out=out,
        hidden=zero_hidden(N),
        opp_hidden=zero_hidden(G, n * 3),
        kinds=_sample_kinds(k_kinds, (N, 3), heuristic_frac, bot_probs, pool.size, league_seat),
        active=active,
        done_prev=jnp.zeros(N, bool),
    )


def _critic_input(s: E.State, obs0):
    return jnp.concatenate([obs0, jax.vmap(E.privileged_input)(s)], axis=-1)


def make_rollout(cfg: TrainConfig, opp_head: HeadConfig):
    env, head = cfg.env, cfg.head
    N, G, T = cfg.num_envs, cfg.opp_groups, cfg.rollout
    n = N // G
    actor, critic = Actor(env.num_actions), Critic()
    groups = jnp.arange(N) // n
    league_prob = _league_prob(cfg)

    def opponents_act(key, params, alphas, hidden, obs, mask):
        """vmapped over groups: each group runs one frozen snapshot on its own seats."""

        def one(k, p, a, h, o, m):
            h, logits = actor.apply(p, h, o)
            return h, entmax.sample(k, entmax.policy_probs(opp_head, logits, m, a))

        return jax.vmap(one)(jax.random.split(key, G), params, alphas, hidden, obs, mask)

    def tick(carry: Carry, key, params, critic_params, pool: Pool, alpha, heuristic_frac, bot_probs):
        k_bot, k_act, k_opp, k_reset, k_kinds, k_active = jax.random.split(key, 6)
        s, out = carry.state, carry.out

        # Learner.
        obs0, mask0 = out.obs[:, 0], out.mask[:, 0]
        hidden, logits = actor.apply(params, carry.hidden, obs0)
        p = entmax.policy_probs(head, logits, mask0, alpha)
        action = entmax.sample(k_act, p)
        prob = jnp.take_along_axis(p, action[:, None], axis=1)[:, 0]
        critic_in = _critic_input(s, obs0)
        value = critic.apply(critic_params, critic_in)

        # Opponents.
        bot_acts = jax.vmap(bots.all_bot_actions, (None, 0, 0, 0))(env, jax.random.split(k_bot, N), s, out)
        opp_obs = out.obs[:, 1:].reshape(G, n * 3, R.OBS_DIM)
        opp_mask = out.mask[:, 1:].reshape(G, n * 3, env.num_actions)
        active_params = jax.tree.map(lambda x: x[carry.active], pool.params)
        opp_hidden, opp_policy = opponents_act(
            k_opp, active_params, pool.alphas[carry.active], carry.opp_hidden, opp_obs, opp_mask
        )
        opp_policy = opp_policy.reshape(N, 3)
        # Bot actions are [N, NUM_BOTS, 4]: select by each seat's kind (policy seats clip to 0).
        safe_kinds = jnp.maximum(carry.kinds, 0)
        seats = jnp.arange(1, 4)[None, :]
        opp_bots = bot_acts[jnp.arange(N)[:, None], safe_kinds, seats]
        opp_actions = jnp.where(carry.kinds == POLICY_SEAT, opp_policy, opp_bots)
        actions = jnp.concatenate([action[:, None], opp_actions], axis=1)

        s2, out2, reward, done, wealth = jax.vmap(E.step, (None, 0, 0))(env, s, actions)
        transition = Transition(
            obs=obs0, mask=mask0, critic_in=critic_in, hidden=carry.hidden, done_prev=carry.done_prev,
            action=action, prob=prob, value=value, reward=reward[:, 0] * cfg.reward_scale, done=done,
        )

        # Bookkeeping for games that just ended, before any reset.
        top = jnp.isclose(wealth, wealth.max(axis=1, keepdims=True), atol=1e-3)
        win = (top / top.sum(axis=1, keepdims=True))[:, 0]
        has_policy_opp = (carry.kinds == POLICY_SEAT).any(axis=1)
        counted = done & has_policy_opp
        member = carry.active[groups]
        K = pool.win_rate.shape[0]
        stats = {
            "episodes": done.sum(),
            "profit_sum": jnp.where(done, wealth[:, 0] - R.START_WEALTH, 0.0).sum(),
            "win_sum": jnp.where(done, win, 0.0).sum(),
            "support": entmax.support_size(head, p, alpha).mean(),
            "legal": mask0.sum(axis=-1).mean(),
            "entropy": entmax.tsallis_entropy(p, alpha).mean(),
            "top_prob": p.max(axis=-1).mean(),
            "decoy_mass": p[:, env.num_real_actions:].sum(axis=-1).mean(),
            "decoy_support": (p[:, env.num_real_actions:] > 0).sum(axis=-1).mean(),
            "lifts": jnp.where(done, s2.n_lift[:, 0], 0).sum(),
            "hits": jnp.where(done, s2.n_hit[:, 0], 0).sum(),
            "placed": jnp.where(done, s2.n_placed[:, 0], 0).sum(),
            "accepted": jnp.where(done, s2.n_accepted[:, 0], 0).sum(),
            "burned": jnp.where(done, s2.burned, 0.0).sum(),
            "pool_wins": jnp.zeros(K).at[member].add(jnp.where(counted, win, 0.0)),
            "pool_games": jnp.zeros(K).at[member].add(counted.astype(jnp.float32)),
            # Share of opponent seat-ticks by kind: bots, league members, own snapshots (Gate S3).
            "bot_seat_frac": (carry.kinds != POLICY_SEAT).mean(),
            "league_seat_frac": ((carry.kinds == POLICY_SEAT) & (member >= cfg.pool_size)[:, None]).mean(),
        }

        def with_resets(_):
            fresh_s, fresh_out = jax.vmap(E.reset, (None, 0))(env, jax.random.split(k_reset, N))
            pick = lambda a, b: jnp.where(done.reshape(-1, *([1] * (a.ndim - 1))), a, b)
            new_s = jax.tree.map(pick, fresh_s, s2)
            new_out = jax.tree.map(pick, fresh_out, out2)
            group_done = done.reshape(G, n).any(axis=1)
            new_active = jnp.where(
                group_done, _sample_active(k_active, G, pool, cfg.pfsp_q, cfg.pool_size, league_prob), carry.active
            )
            # Seats are drawn after the group's opponent, which decides whether policy seats exist.
            league_seat = (new_active >= cfg.pool_size)[groups][:, None] if cfg.league else None
            new_kinds = jnp.where(
                done[:, None],
                _sample_kinds(k_kinds, (N, 3), heuristic_frac, bot_probs, pool.size, league_seat),
                carry.kinds,
            )
            new_hidden = jnp.where(done[:, None], 0.0, hidden)
            new_opp_hidden = jnp.where(group_done[:, None, None], 0.0, opp_hidden)
            return new_s, new_out, new_kinds, new_active, new_hidden, new_opp_hidden

        def no_resets(_):
            return s2, out2, carry.kinds, carry.active, hidden, opp_hidden

        # A scalar cond, so that a tick with no finished game skips the batched reset.
        ns, nout, nkinds, nactive, nhidden, nopp = jax.lax.cond(done.any(), with_resets, no_resets, None)
        return (
            Carry(ns, nout, nhidden, nopp, nkinds, nactive, done),
            (transition, stats),
        )

    @jax.jit
    def rollout(carry, key, params, critic_params, pool, alpha, heuristic_frac, bot_probs):
        keys = jax.random.split(key, T)

        def body(c, k):
            return tick(c, k, params, critic_params, pool, alpha, heuristic_frac, bot_probs)

        carry, (traj, stats) = jax.lax.scan(body, carry, keys)
        last_value = critic.apply(critic_params, _critic_input(carry.state, carry.out.obs[:, 0]))
        return carry, traj, stats, last_value

    return rollout


def compute_gae(cfg: TrainConfig, traj: Transition, last_value):
    def body(acc, x):
        reward, value, next_value, done = x
        delta = reward + cfg.gamma * next_value * (1.0 - done) - value
        acc = delta + cfg.gamma * cfg.gae_lambda * (1.0 - done) * acc
        return acc, acc

    next_values = jnp.concatenate([traj.value[1:], last_value[None]], axis=0)
    _, adv = jax.lax.scan(
        body, jnp.zeros_like(last_value), (traj.reward, traj.value, next_values, traj.done.astype(jnp.float32)),
        reverse=True,
    )
    return adv, adv + traj.value


def make_update(cfg: TrainConfig, optimizer):
    env, head = cfg.env, cfg.head
    actor, critic = Actor(env.num_actions), Critic()
    L = cfg.bptt
    chunks = cfg.rollout // L
    assert cfg.rollout % L == 0, "rollout must be a multiple of the BPTT chunk"
    total_chunks = chunks * cfg.num_envs
    mb_chunks = total_chunks // cfg.minibatches

    def to_chunks(x):
        """[T, N, ...] -> [L, chunks * N, ...]."""
        T, N = x.shape[:2]
        x = x.reshape(chunks, L, N, *x.shape[2:])
        x = jnp.swapaxes(x, 1, 2).reshape(total_chunks, L, *x.shape[3:])
        return jnp.swapaxes(x, 0, 1)

    def forward(params, batch):
        """Probabilities along each chunk, restarting at episode boundaries."""

        def step(h, x):
            o, m, d = x
            h = jnp.where(d[:, None], 0.0, h)
            h, logits = actor.apply(params, h, o)
            return h, logits

        _, logits = jax.lax.scan(step, batch["hidden0"], (batch["obs"], batch["mask"], batch["done_prev"]))
        return logits

    def loss_fn(train, batch, alpha, entropy_coef):
        logits = forward(train["actor"], batch)
        # The ratio is taken directly: pi_new(a) may be an exact zero, where log is -inf.
        p = entmax.policy_probs(head, logits, batch["mask"], alpha)
        new_prob = jnp.take_along_axis(p, batch["action"][..., None], axis=-1)[..., 0]
        ratio = new_prob / batch["prob"]
        adv = batch["adv"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv).mean()

        value = critic.apply(train["critic"], batch["critic_in"])
        clipped = batch["value"] + jnp.clip(value - batch["value"], -cfg.clip, cfg.clip)
        vf = 0.5 * jnp.maximum((value - batch["ret"]) ** 2, (clipped - batch["ret"]) ** 2).mean()

        entropy = entmax.tsallis_entropy(p, alpha).mean()
        total = pg + cfg.vf_coef * vf - entropy_coef * entropy
        return total, {
            "pg_loss": pg,
            "vf_loss": vf,
            "entropy_bonus": entropy,
            "clip_frac": (jnp.abs(ratio - 1.0) > cfg.clip).mean(),
            "ratio_zero_frac": (new_prob == 0).mean(),
        }

    def divergence(old_params, new_params, batch, alpha):
        """Total variation, and KL over the shared support (approximate KL can blow up)."""
        p_old = entmax.policy_probs(head, forward(old_params, batch), batch["mask"], alpha)
        p_new = entmax.policy_probs(head, forward(new_params, batch), batch["mask"], alpha)
        tv = 0.5 * jnp.abs(p_old - p_new).sum(axis=-1).mean()
        shared = (p_old > 0) & (p_new > 0)
        q_old = jnp.where(shared, p_old, 0.0)
        q_new = jnp.where(shared, p_new, 0.0)
        mass_old = jnp.maximum(q_old.sum(-1, keepdims=True), 1e-12)
        mass_new = jnp.maximum(q_new.sum(-1, keepdims=True), 1e-12)
        q_old, q_new = q_old / mass_old, q_new / mass_new
        safe_old, safe_new = jnp.where(shared, q_old, 1.0), jnp.where(shared, q_new, 1.0)
        kl = jnp.where(shared, q_old * (jnp.log(safe_old) - jnp.log(safe_new)), 0.0).sum(-1).mean()
        return {"tv": tv, "kl_shared": kl, "support_lost_frac": ((p_old > 0) & (p_new == 0)).sum(-1).mean()}

    @jax.jit
    def update(train, opt_state, traj: Transition, adv, ret, key, alpha, entropy_coef, actor_scale=1.0):
        chunked = {
            "obs": to_chunks(traj.obs),
            "mask": to_chunks(traj.mask),
            "critic_in": to_chunks(traj.critic_in),
            "done_prev": to_chunks(traj.done_prev),
            "action": to_chunks(traj.action),
            "prob": to_chunks(traj.prob),
            "value": to_chunks(traj.value),
            "adv": to_chunks(adv),
            "ret": to_chunks(ret),
        }
        hidden0 = to_chunks(traj.hidden)[0]
        old_actor = train["actor"]

        def take(idx):
            batch = jax.tree.map(lambda x: x[:, idx], chunked)
            batch["hidden0"] = hidden0[idx]
            return batch

        def minibatch(state, idx):
            train, opt_state = state
            (_, info), grads = jax.value_and_grad(loss_fn, has_aux=True)(train, take(idx), alpha, entropy_coef)
            # actor_scale = 0 trains the critic alone (warm-up for a warm-started actor).
            grads = {**grads, "actor": jax.tree.map(lambda g: g * actor_scale, grads["actor"])}
            updates, opt_state = optimizer.update(grads, opt_state, train)
            info["grad_norm"] = optax.global_norm(grads)
            return (optax.apply_updates(train, updates), opt_state), info

        def epoch(state, k):
            perm = jax.random.permutation(k, total_chunks)[: mb_chunks * cfg.minibatches]
            return jax.lax.scan(minibatch, state, perm.reshape(cfg.minibatches, mb_chunks))

        k_epochs, k_diag = jax.random.split(key)
        (train, opt_state), infos = jax.lax.scan(epoch, (train, opt_state), jax.random.split(k_epochs, cfg.epochs))
        info = jax.tree.map(jnp.mean, infos)
        diag_idx = jax.random.permutation(k_diag, total_chunks)[:mb_chunks]
        info.update(divergence(old_actor, train["actor"], take(diag_idx), alpha))
        var_ret = jnp.var(ret)
        info["explained_var"] = 1.0 - jnp.var(ret - traj.value) / jnp.maximum(var_ret, 1e-8)
        return train, opt_state, info

    return update


def _save(path: Path, params, alpha, cfg: TrainConfig, extra=None):
    payload = {
        "params": jax.tree.map(np.asarray, params),
        "alpha": float(alpha),
        "config": cfg.to_dict(),
        **(extra or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def load_checkpoint(path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def train(
    cfg: TrainConfig,
    outdir: Optional[str] = None,
    fixed_opponent: Optional[dict] = None,
    fixed_bots: Optional[tuple] = None,
    use_bc: bool = True,
    verbose: bool = True,
    init_actor: Optional[dict] = None,
    critic_warmup: int = 0,
):
    """Run one training run.

    Default is self-play with PFSP and heuristics. Pass `fixed_opponent`
    ({"params", "alpha", "head"}) or `fixed_bots` (bot ids) to train a best response;
    neither takes snapshots nor swaps opponents. `init_actor` starts the actor from given
    params instead of BC; `critic_warmup` then freezes it for that many updates, so the
    fresh critic cannot wreck a good starting policy.

    With `cfg.checkpoint_every > 0` and an `outdir`, intermediate actors are written as
    `ck_{update:04d}.pkl` in the same format as `final.pkl`, so `best_response.py --checkpoint`
    reads them directly. Saving consumes no randomness, so a run with checkpointing on follows
    the same trajectory as the same seed without it.
    """
    env, head = cfg.env, cfg.head
    out = Path(outdir) if outdir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    key = jax.random.PRNGKey(cfg.seed)
    key, k_actor, k_critic, k_bc, k_carry = jax.random.split(key, 5)

    actor, critic = Actor(env.num_actions), Critic()
    actor_params = actor.init(k_actor, zero_hidden(1), jnp.zeros((1, R.OBS_DIM)))
    critic_params = critic.init(k_critic, jnp.zeros((1, CRITIC_INPUT)))

    bc_history = []
    if init_actor is not None:
        actor_params = jax.tree.map(jnp.asarray, init_actor)
    elif use_bc and cfg.bc_games > 0:
        t0 = time.perf_counter()
        actor_params, bc_history = BC.pretrain(cfg, actor_params, k_bc)
        if verbose:
            print(f"BC done in {time.perf_counter() - t0:.0f}s: {bc_history[-1]}", flush=True)
        if out:
            (out / "bc.json").write_text(json.dumps(bc_history, indent=2))

    num_updates = cfg.num_updates
    grad_steps = num_updates * cfg.epochs * cfg.minibatches
    lr = optax.linear_schedule(cfg.lr, 0.0, grad_steps) if cfg.anneal_lr else cfg.lr
    optimizer = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(lr, eps=1e-5))
    train_state = {"actor": actor_params, "critic": critic_params}
    opt_state = optimizer.init(train_state)

    self_play = fixed_opponent is None and fixed_bots is None
    if fixed_opponent is not None:
        pool = fixed_opponent_pool(cfg, fixed_opponent["params"], fixed_opponent["alpha"])
        opp_head = fixed_opponent["head"]
        heuristic_frac, bot_probs = 0.0, UNIFORM_ZOO
    elif fixed_bots is not None:
        pool = _new_pool(cfg, actor_params)
        opp_head = head
        heuristic_frac = 1.0
        counts = np.array([list(fixed_bots).count(b) for b in bots.ZOO], np.float32)
        bot_probs = jnp.asarray(counts / counts.sum())
    else:
        league = load_league(cfg.league, env) if cfg.league else None
        pool = _new_pool(cfg, actor_params, league)
        opp_head = head
        heuristic_frac, bot_probs = cfg.heuristic_frac, UNIFORM_ZOO
        if cfg.league or cfg.snapshot_alphas:
            # Members trained (or read out) with different heads share one exact read-out. The
            # learner's own snapshots, at its own alpha, then act exactly as under its own head.
            assert head.mode in PLAIN_MODES and head.epsilon == 0 and head.top_p == 0, head
            assert head.alpha_start == head.alpha_end == PLAIN_MODES[head.mode], head
            assert all(mixed_alpha_ok(a) for a in cfg.snapshot_alphas), cfg.snapshot_alphas
            assert cfg.swap_at_frac is None, "the league share assumes a fixed heuristic_frac"
            opp_head = MIXED
    # Draws for snapshot read-out alphas use their own stream, so the JAX key sequence (and so
    # everything else about the run) does not depend on whether they are on.
    snapshot_rng = np.random.default_rng(cfg.seed + 7_919)

    rollout = make_rollout(cfg, opp_head)
    update = make_update(cfg, optimizer)
    carry = init_carry(cfg, k_carry, pool, heuristic_frac, bot_probs)

    log = open(out / "metrics.jsonl", "w") if out else None
    swap_update = (
        int(cfg.swap_at_frac * num_updates) if (self_play and cfg.swap_at_frac is not None) else None
    )
    next_eval = 0
    t_start = time.perf_counter()
    env_steps = 0
    train_seconds = 0.0
    history = []
    snapshots = 0  # Snapshots taken so far; paces checkpointing in self-play.

    def run_eval(n_games, seed_offset):
        params = train_state["actor"]
        k = jax.random.PRNGKey(cfg.seed * 100_003 + seed_offset)
        alpha_now = head.alpha_at(update_i / max(num_updates, 1))
        return {
            "pool": M.evaluate_policy(env, head, params, alpha_now, k, n_games, M.FIXED_POOL),
            "alpha": alpha_now,
        }

    update_i = 0
    for update_i in range(num_updates):
        frac = update_i / max(num_updates, 1)
        alpha = head.alpha_at(frac)
        alpha_j = jnp.asarray(alpha, jnp.float32)

        if env_steps >= next_eval and cfg.eval_every > 0:
            record = {"type": "eval", "update": update_i, "env_steps": env_steps, **run_eval(cfg.eval_games, update_i)}
            if out:
                log.write(json.dumps(record) + "\n")
                log.flush()
            history.append(record)
            if verbose:
                print(f"[eval] steps={env_steps:>11,} pool={record['pool']['profit']:+7.2f} win={record['pool']['win_rate']:.1%}", flush=True)
            next_eval += cfg.eval_every

        if swap_update is not None and update_i == swap_update:
            if out:
                _save(out / "preswap.pkl", train_state["actor"], alpha, cfg, {"env_steps": env_steps})
            heuristic_frac, bot_probs = cfg.swap_heuristic_frac, MARKETMAKER_ONLY
            if verbose:
                print(f"[swap] update {update_i}: opponents now MarketMaker-heavy", flush=True)

        t0 = time.perf_counter()
        key, k_roll, k_update = jax.random.split(key, 3)
        carry, traj, stats, last_value = rollout(
            carry, k_roll, train_state["actor"], train_state["critic"], pool, alpha_j,
            jnp.asarray(heuristic_frac, jnp.float32), bot_probs,
        )
        adv, ret = compute_gae(cfg, traj, last_value)
        train_state, opt_state, info = update(
            train_state, opt_state, traj, adv, ret, k_update, alpha_j, jnp.asarray(cfg.entropy_coef, jnp.float32),
            jnp.asarray(0.0 if update_i < critic_warmup else 1.0, jnp.float32),
        )
        info = jax.block_until_ready(info)
        train_seconds += time.perf_counter() - t0
        env_steps += cfg.steps_per_update

        # PFSP win-rate EMA.
        games = stats["pool_games"].sum(axis=0)
        wins = stats["pool_wins"].sum(axis=0)
        seen = games > 0
        rate = wins / jnp.maximum(games, 1.0)
        pool = pool.replace(
            win_rate=jnp.where(seen, (1 - cfg.pfsp_ema) * pool.win_rate + cfg.pfsp_ema * rate, pool.win_rate)
        )

        episodes = int(stats["episodes"].sum())
        record = {
            "type": "update",
            "update": update_i,
            "env_steps": env_steps,
            "alpha": alpha,
            "episodes": episodes,
            "train_profit": float(stats["profit_sum"].sum()) / max(episodes, 1),
            "train_win": float(stats["win_sum"].sum()) / max(episodes, 1),
            "support": float(stats["support"].mean()),
            "legal": float(stats["legal"].mean()),
            "entropy": float(stats["entropy"].mean()),
            "top_prob": float(stats["top_prob"].mean()),
            "decoy_mass": float(stats["decoy_mass"].mean()),
            "decoy_support": float(stats["decoy_support"].mean()),
            "lifts": float(stats["lifts"].sum()) / max(episodes, 1),
            "hits": float(stats["hits"].sum()) / max(episodes, 1),
            "placed": float(stats["placed"].sum()) / max(episodes, 1),
            "accepted": float(stats["accepted"].sum()) / max(episodes, 1),
            "burned": float(stats["burned"].sum()) / max(episodes, 1),
            "pool_size": int(pool.size),
            # PFSP state, so the weighting is recoverable after the run. The j-th snapshot
            # (1-indexed) sits in slot (j - 1) % pool_size, so `next_slot` orders the lineage:
            # slot `next_slot` is the oldest member still held.
            "pool_next_slot": int(pool.next_slot),
            "pool_win_rate": [round(float(w), 4) for w in pool.win_rate[: int(pool.size)]],
            "pool_alphas": [round(float(a), 3) for a in pool.alphas[: int(pool.size)]],
            "pool_games": [int(g) for g in games[: int(pool.size)]],
            "league_games": [int(g) for g in games[cfg.pool_size:]],
            "league_win_rate": [round(float(w), 4) for w in pool.win_rate[cfg.pool_size:]],
            "bot_seat_frac": float(stats["bot_seat_frac"].mean()),
            "league_seat_frac": float(stats["league_seat_frac"].mean()),
            "swapped": bool(swap_update is not None and update_i >= swap_update),
            "steps_per_sec": env_steps / max(train_seconds, 1e-9),
            **{k: float(v) for k, v in info.items()},
        }
        if out:
            log.write(json.dumps(record) + "\n")
            log.flush()
        history.append(record)
        if verbose and (update_i % 10 == 0 or update_i == num_updates - 1):
            print(
                f"u={update_i:4d}/{num_updates} steps={env_steps:>11,} train={record['train_profit']:+7.2f} "
                f"lift={record['lifts']:.2f} hit={record['hits']:.2f} "
                f"supp={record['support']:6.1f}/{record['legal']:6.1f} H={record['entropy']:.3f} "
                f"tv={record['tv']:.3f} ev={record['explained_var']:+.2f} sps={record['steps_per_sec']:,.0f}",
                flush=True,
            )

        took_snapshot = (
            self_play
            and update_i + 1 >= cfg.snapshot_warmup
            and (update_i + 1 - cfg.snapshot_warmup) % cfg.snapshot_every == 0
        )
        if took_snapshot:
            snap_alpha = float(snapshot_rng.choice(cfg.snapshot_alphas)) if cfg.snapshot_alphas else alpha_j
            pool = add_snapshot(pool, train_state["actor"], snap_alpha, cfg.pool_size)
            snapshots += 1
        if cfg.checkpoint_every > 0 and out:
            # In self-play, checkpoint with the snapshots, so every saved policy is also a pool
            # member. A best-response run takes none, so fall back to the equivalent cadence.
            due = (
                (took_snapshot and snapshots % cfg.checkpoint_every == 0)
                if self_play
                else ((update_i + 1) % (cfg.checkpoint_every * cfg.snapshot_every) == 0)
            )
            if due:
                _save(
                    out / f"ck_{update_i + 1:04d}.pkl", train_state["actor"], alpha, cfg,
                    {"env_steps": env_steps, "update": update_i + 1, "snapshots": snapshots},
                )

    final_alpha = head.alpha_at(1.0)
    final = {"env_steps": env_steps, "alpha": final_alpha}
    k_final = jax.random.PRNGKey(cfg.seed * 100_003 + 999_983)
    for name, opp in (("pool", M.FIXED_POOL), ("bayes3", M.ALL_BAYES)):
        final[name] = M.evaluate_policy(env, head, train_state["actor"], final_alpha, k_final, cfg.final_eval_games, opp)
    final["wall_seconds"] = time.perf_counter() - t_start
    final["train_steps_per_sec"] = env_steps / max(train_seconds, 1e-9)
    if out:
        log.write(json.dumps({"type": "final", **final}) + "\n")
        log.close()
        (out / "final.json").write_text(json.dumps(final, indent=2))
        _save(out / "final.pkl", train_state["actor"], final_alpha, cfg, {"env_steps": env_steps})
    if verbose:
        print(
            f"[final] pool={final['pool']['profit']:+.2f}±{final['pool']['profit_se']:.2f} "
            f"win={final['pool']['win_rate']:.1%}  bayes3={final['bayes3']['profit']:+.2f}±{final['bayes3']['profit_se']:.2f} "
            f"wall={final['wall_seconds']:.0f}s sps={final['train_steps_per_sec']:,.0f}",
            flush=True,
        )
    return train_state, final, history
