"""Static game tables, the action layout and the two action-space sweeps."""
from __future__ import annotations

from math import comb
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

NUM_PLAYERS = 4
NUM_SUITS = 4
HAND_SIZE = 10
NUM_TICKS = 240
START_WEALTH = 350.0
ANTE = 50.0
POT = NUM_PLAYERS * ANTE
GOAL_CARD_PAYOUT = 10.0
MAX_PRICE = 30.0
OBS_DIM = 69
HIDDEN_SIZE = 128
SHAPING_BETA = 0.5
GEOMETRIC_R = 2.0  # CS224R's r for the fundamentalist's majority value.

# Suits: 0 spades, 1 clubs (black); 2 hearts, 3 diamonds (red). Table 1 of Ozerov et al.
_DECKS = np.array(
    [
        [12, 8, 10, 10], [12, 10, 8, 10], [12, 10, 10, 8],
        [8, 12, 10, 10], [10, 12, 8, 10], [10, 12, 10, 8],
        [8, 10, 12, 10], [10, 8, 12, 10], [10, 10, 12, 8],
        [8, 10, 10, 12], [10, 8, 10, 12], [10, 10, 8, 12],
    ],
    dtype=np.int32,
)
_COLOUR_PARTNER = np.array([1, 0, 3, 2])
# The goal is derived from the deck: Ozerov's "decks 3j..3j+2 have goal j" indexes the
# common suit, not the goal, and contradicts their own table.
_GOAL = _COLOUR_PARTNER[_DECKS.argmax(axis=1)]
_GOAL_COUNT = _DECKS[np.arange(12), _GOAL]
_BONUS = POT - GOAL_CARD_PAYOUT * _GOAL_COUNT  # 120 for an 8-card goal, 100 for 10.
_MAJORITY = _GOAL_COUNT // 2 + 1  # 5 for 8 cards, 6 for 10.


def _value_table() -> np.ndarray:
    """v(i, jn): value of one more goal card holding jn, if deck i is in play."""
    r = GEOMETRIC_R
    table = np.zeros((12, 14), dtype=np.float32)
    for i in range(12):
        a = _BONUS[i] * (1 - r) / (1 - r ** int(_MAJORITY[i]))
        for jn in range(14):
            table[i, jn] = GOAL_CARD_PAYOUT + (a * r**jn if jn < _MAJORITY[i] else 0.0)
    return table


def _log_choose_table() -> np.ndarray:
    """log C(deck_i[s], c) for c in 0..12, -inf when c exceeds the deck's count."""
    table = np.full((12, 4, 13), -np.inf, dtype=np.float32)
    for i in range(12):
        for s in range(4):
            for c in range(int(_DECKS[i, s]) + 1):
                table[i, s, c] = np.log(comb(int(_DECKS[i, s]), c))
    return table


_V = _value_table()

DECKS = jnp.asarray(_DECKS)
GOAL_SUIT = jnp.asarray(_GOAL)
GOAL_ONE_HOT = jnp.asarray(np.eye(4, dtype=np.float32)[_GOAL])  # [12, 4]
BONUS = jnp.asarray(_BONUS.astype(np.float32))
VALUE_TABLE = jnp.asarray(_V)  # [12, 14]
CUM_VALUE_TABLE = jnp.asarray(  # [12, 14]: sum of v(i, k) for k < h.
    np.concatenate([np.zeros((12, 1), np.float32), np.cumsum(_V, axis=1)[:, :-1]], axis=1)
)
LOG_CHOOSE = jnp.asarray(_log_choose_table())


class EnvConfig(NamedTuple):
    """The knob. Hashable, so it is safe as a static jit argument."""

    num_prices: int = 30
    num_decoys: int = 0
    shaping_beta: float = SHAPING_BETA

    @property
    def price_step(self) -> float:
        return MAX_PRICE / self.num_prices

    @property
    def base(self) -> int:
        """First action index after no_op and the place_* block."""
        return 1 + 8 * self.num_prices

    @property
    def num_real_actions(self) -> int:
        return self.base + 16

    @property
    def num_actions(self) -> int:
        return self.num_real_actions + self.num_decoys

    @property
    def name(self) -> str:
        return f"P{self.num_prices}_K{self.num_decoys}"

    def prices(self) -> jnp.ndarray:
        return self.price_step * jnp.arange(1, self.num_prices + 1, dtype=jnp.float32)


# Action layout: 0 no_op | place_bid(s, p) | place_ask(s, p) | cancel_bid(s) |
# cancel_ask(s) | lift(s) | hit(s) | decoys.
def act_bid(env: EnvConfig, suit, idx):
    return 1 + suit * env.num_prices + idx


def act_ask(env: EnvConfig, suit, idx):
    return 1 + 4 * env.num_prices + suit * env.num_prices + idx


def act_cancel_bid(env: EnvConfig, suit):
    return env.base + suit


def act_cancel_ask(env: EnvConfig, suit):
    return env.base + 4 + suit


def act_lift(env: EnvConfig, suit):
    return env.base + 8 + suit


def act_hit(env: EnvConfig, suit):
    return env.base + 12 + suit


RESOLUTION_SWEEP = tuple(EnvConfig(num_prices=p) for p in (10, 30, 60, 120))
PADDING_SWEEP = tuple(EnvConfig(num_prices=30, num_decoys=k) for k in (0, 240, 720, 1680))
ALL_SIZES = tuple(dict.fromkeys(RESOLUTION_SWEEP + PADDING_SWEEP))  # 7: P30/K0 is shared.
FIX_ARM_SIZES = (EnvConfig(30, 0), EnvConfig(120, 0), EnvConfig(30, 1680))
