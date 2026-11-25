"""Play whole games between any mix of bots and frozen policies, always sampling actions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Union

import jax
import jax.numpy as jnp
import numpy as np

from . import bots, entmax, env as E
from . import rules as R
from .entmax import HeadConfig
from .networks import Actor, zero_hidden
from .rules import EnvConfig

BATCH_GAMES = 4096
Seat = Union[int, HeadConfig]  # A bot id, or the head of a policy seat.


@dataclass
class MatchResult:
    wealth: np.ndarray  # [games, 4]
    wins: np.ndarray  # [games, 4], split on ties
    n_placed: np.ndarray
    n_accepted: np.ndarray
    n_lift: np.ndarray
    n_hit: np.ndarray
    burned: np.ndarray
    records: Optional[object] = None

    @property
    def profit(self) -> np.ndarray:
        return self.wealth - R.START_WEALTH

    def summary(self, seat: int = 0) -> dict:
        profit = self.profit[:, seat]
        return {
            "profit": float(profit.mean()),
            "profit_se": float(profit.std() / np.sqrt(len(profit))),
            "win_rate": float(self.wins[:, seat].mean()),
            "lifts": float(self.n_lift[:, seat].mean()),
            "hits": float(self.n_hit[:, seat].mean()),
            "acceptance": float(self.n_accepted[:, seat].sum() / max(self.n_placed[:, seat].sum(), 1)),
        }


_RUNNERS: dict = {}


def _make_runner(env: EnvConfig, seats: tuple, recorder: Optional[Callable], batch: int):
    actor = Actor(env.num_actions)
    policy_seats = [i for i, seat in enumerate(seats) if isinstance(seat, HeadConfig)]

    def one_tick(carry, _, params, alphas):
        s, out, hidden, key = carry
        key, k_bot, k_pol = jax.random.split(key, 3)
        bot_keys = jax.random.split(k_bot, batch)
        bot_actions = jax.vmap(bots.all_bot_actions, (None, 0, 0, 0))(env, bot_keys, s, out)
        actions = []
        probs = {}
        new_hidden = {}
        pol_keys = jax.random.split(k_pol, 4)
        for i, seat in enumerate(seats):
            if i in policy_seats:
                h, logits = actor.apply(params[i], hidden[i], out.obs[:, i])
                p = entmax.policy_probs(seat, logits, out.mask[:, i], alphas[i])
                actions.append(entmax.sample(pol_keys[i], p))
                probs[i] = p
                new_hidden[i] = h
            else:
                actions.append(bot_actions[:, seat, i])
        actions = jnp.stack(actions, axis=1)
        record = None if recorder is None else recorder(s, out, actions, probs)
        s2, out2, _, _, wealth = jax.vmap(E.step, (None, 0, 0))(env, s, actions)
        return (s2, out2, new_hidden, key), (record, wealth)

    @jax.jit
    def run(params, alphas, key):
        k_reset, k_play = jax.random.split(key)
        s, out = jax.vmap(E.reset, (None, 0))(env, jax.random.split(k_reset, batch))
        hidden = {i: zero_hidden(batch) for i in policy_seats}

        def body(carry, x):
            return one_tick(carry, x, params, alphas)

        (s, _, _, _), (records, wealth) = jax.lax.scan(
            body, (s, out, hidden, k_play), None, length=R.NUM_TICKS
        )
        return s, records, wealth[-1]

    return run


def play(
    env: EnvConfig,
    seats: Sequence[Seat],
    key,
    n_games: int,
    params: Optional[dict] = None,
    alphas: Optional[dict] = None,
    recorder: Optional[Callable] = None,
    batch: int = BATCH_GAMES,
) -> MatchResult:
    """Play `n_games`. `params` and `alphas` are keyed by seat for each policy seat."""
    seats = tuple(seats)
    batch = min(batch, n_games)
    cache_key = (env, seats, recorder, batch)
    if cache_key not in _RUNNERS:
        _RUNNERS[cache_key] = _make_runner(env, seats, recorder, batch)
    run = _RUNNERS[cache_key]
    params = params or {}
    alphas = {i: jnp.asarray(a, jnp.float32) for i, a in (alphas or {}).items()}
    parts: dict[str, list] = {k: [] for k in ("wealth", "placed", "accepted", "lift", "hit", "burned")}
    record_parts = []
    done = 0
    while done < n_games:
        key, sub = jax.random.split(key)
        s, records, wealth = run(params, alphas, sub)
        parts["wealth"].append(np.asarray(wealth))
        parts["placed"].append(np.asarray(s.n_placed))
        parts["accepted"].append(np.asarray(s.n_accepted))
        parts["lift"].append(np.asarray(s.n_lift))
        parts["hit"].append(np.asarray(s.n_hit))
        parts["burned"].append(np.asarray(s.burned))
        if recorder is not None:
            record_parts.append(jax.tree.map(np.asarray, records))
        done += batch
    merged = {k: np.concatenate(v)[:n_games] for k, v in parts.items()}
    wealth = merged["wealth"]
    top = np.isclose(wealth, wealth.max(axis=1, keepdims=True), atol=1e-3)
    wins = top / top.sum(axis=1, keepdims=True)
    all_records = None
    if recorder is not None:
        # Records are stacked [T, batch, ...]; join along the game axis.
        all_records = jax.tree.map(lambda *xs: np.concatenate(xs, axis=1)[:, :n_games], *record_parts)
    return MatchResult(
        wealth, wins, merged["placed"], merged["accepted"], merged["lift"], merged["hit"],
        merged["burned"], all_records,
    )


FIXED_POOL = (bots.FAIRVALUE, bots.BAYESIAN, bots.MARKETMAKER)
ALL_BAYES = (bots.BAYESIAN, bots.BAYESIAN, bots.BAYESIAN)


def evaluate_policy(env, head, params, alpha, key, n_games, opponents=FIXED_POOL) -> dict:
    """Mean chips per game for a policy in seat 0 against three bots."""
    result = play(env, (head, *opponents), key, n_games, {0: params}, {0: alpha})
    return result.summary(0)
