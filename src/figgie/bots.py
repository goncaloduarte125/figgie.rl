"""The CS224R heuristic zoo, on any price grid, plus two controls.

FairValue, Conservative and MarketMaker use the initial-hand posterior and ignore the
majority bonus. Bayesian is the Ozerov fundamentalist with r = 2. All return an action per
seat; anything illegal when executed is a no-op in the env.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from . import rules as R
from .env import Observation, State
from .rules import EnvConfig

RANDOM, FAIRVALUE, CONSERVATIVE, MARKETMAKER, BAYESIAN, LEAKY, NOOP = range(7)
NUM_BOTS = 7
ZOO = (RANDOM, FAIRVALUE, CONSERVATIVE, MARKETMAKER, BAYESIAN)
BOT_NAMES = ("Random", "FairValue", "Conservative", "MarketMaker", "Bayesian", "Leaky", "NoOp")
FV_EDGE = 2.0
CONSERVATIVE_EDGE = 4.0
CONSERVATIVE_GATE = 0.4
MM_HALF_SPREAD = 3.0


def _bid(env: EnvConfig, suit, price):
    """Bid at the highest grid price <= price; no_op if that is below the grid."""
    idx = jnp.floor(price / env.price_step + 1e-6).astype(jnp.int32) - 1
    return jnp.where(idx >= 0, R.act_bid(env, suit, jnp.minimum(idx, env.num_prices - 1)), 0)


def _ask(env: EnvConfig, suit, price):
    """Ask at the lowest grid price >= price; no_op if that is above the grid."""
    idx = jnp.ceil(price / env.price_step - 1e-6).astype(jnp.int32) - 1
    return jnp.where(idx < env.num_prices, R.act_ask(env, suit, jnp.maximum(idx, 0)), 0)


def _random(env, key, s, out, seat):
    legal = out.mask[seat][: env.num_real_actions]  # Never burns money on decoys.
    gumbel = jax.random.gumbel(key, legal.shape)
    return jnp.argmax(jnp.where(legal, gumbel, -jnp.inf))


def _fair_value(env, key, s, out, seat, edge, gate):
    v = 10.0 * s.fv_goal[seat]
    hold = s.hands[seat] > 0
    ask, bid = out.ext_ask[seat], out.ext_bid[seat]
    lift_gain = jnp.where(jnp.isfinite(ask) & (ask <= v - edge), v - ask, -1.0)
    hit_gain = jnp.where((bid > 0) & hold & (bid >= v + edge), bid - v, -1.0)
    lift_suit, hit_suit = jnp.argmax(lift_gain), jnp.argmax(hit_gain)
    high = jnp.argmax(v)
    low = jnp.argmin(jnp.where(hold, v, jnp.inf))
    post = jnp.where(
        jax.random.bernoulli(key),
        _bid(env, high, v[high] - edge),
        jnp.where(hold.any(), _ask(env, low, v[low] + edge), 0),
    )
    action = jnp.where(
        (lift_gain[lift_suit] >= 0) & (lift_gain[lift_suit] >= hit_gain[hit_suit]),
        R.act_lift(env, lift_suit),
        jnp.where(hit_gain[hit_suit] >= 0, R.act_hit(env, hit_suit), post),
    )
    return jnp.where(s.fv_goal[seat].max() >= gate, action, 0)


def _market_maker(env, key, s, out, seat):
    suit = jax.random.randint(key, (), 0, 4)
    v = 10.0 * s.fv_goal[seat, suit]
    post_ask = jnp.where(
        (s.asks[seat, suit] == 0) & (s.hands[seat, suit] > 0),
        _ask(env, suit, v + MM_HALF_SPREAD),
        0,
    )
    post_bid = _bid(env, suit, v - MM_HALF_SPREAD)
    return jnp.where((s.bids[seat, suit] == 0) & (post_bid != 0), post_bid, post_ask)


def _bayesian(env, key, s, out, seat):
    k_suit, k_side, k_price = jax.random.split(key, 3)
    suit = jax.random.randint(k_suit, (), 0, 4)
    u = jax.random.uniform(k_price)
    pb = out.belief.eb[seat, suit]
    ps = out.belief.es[seat, suit]
    buy_price = u * pb
    sell_price = ps * (1.0 + u)
    ask, bid = out.ext_ask[seat, suit], out.ext_bid[seat, suit]
    hold = s.hands[seat, suit] > 0
    buy = jnp.where(ask <= buy_price, R.act_lift(env, suit), _bid(env, suit, buy_price))
    sell = jnp.where((bid > 0) & (bid >= sell_price), R.act_hit(env, suit), _ask(env, suit, sell_price))
    return jnp.where(jax.random.bernoulli(k_side), buy, jnp.where(hold, sell, 0))


def _leaky(env, key, s, out, seat):
    """Phase 5 control: quotes are a fixed function of the initial hand, and it never trades."""
    suit = s.tick % 4
    count = s.init_hands[seat, suit].astype(jnp.float32)
    # Alternate sides so that both quotes carry the hand.
    return jnp.where((s.tick // 4) % 2 == 0, _bid(env, suit, count + 1.0), _ask(env, suit, count + 15.0))


def all_bot_actions(env: EnvConfig, key, s: State, out: Observation) -> jnp.ndarray:
    """Every bot's action for every seat: [NUM_BOTS, 4]."""
    keys = jax.random.split(key, 4)

    def per_seat(seat_key, seat):
        k = jax.random.split(seat_key, 5)
        return jnp.stack(
            [
                _random(env, k[0], s, out, seat),
                _fair_value(env, k[1], s, out, seat, FV_EDGE, 0.0),
                _fair_value(env, k[2], s, out, seat, CONSERVATIVE_EDGE, CONSERVATIVE_GATE),
                _market_maker(env, k[3], s, out, seat),
                _bayesian(env, k[4], s, out, seat),
                _leaky(env, key, s, out, seat),
                jnp.zeros((), jnp.int32),
            ]
        ).astype(jnp.int32)

    return jax.vmap(per_seat, out_axes=1)(keys, jnp.arange(4))
