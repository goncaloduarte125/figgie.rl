"""Pure-JAX Figgie: 240 simultaneous ticks, global cancel on any trade.

All functions act on one game; vmap them over games. `step` matches the spec's
`step(state, actions[4]) -> state, obs, reward` with done and info appended.

Conventions the CS224R report leaves open (see README, "Decisions"):
- A place_* that would cross the book is illegal; all trades go through lift/hit.
- Lift and hit take the best external quote. Price ties go to the earlier seat in the
  game's randomised resolution order.
- An action that became invalid earlier in the same tick is a no-op.
- Decoys burn $1, so total wealth is 1,400 minus `burned`.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from . import rules as R
from .rules import EnvConfig

_EYE = jnp.eye(4, dtype=bool)
_ROT = jnp.array([[(s + i) % 4 for i in range(4)] for s in range(4)])  # Self is row 0.


@struct.dataclass
class State:
    hands: jnp.ndarray  # [4, 4] int
    init_hands: jnp.ndarray  # [4, 4] int
    cash: jnp.ndarray  # [4]
    bids: jnp.ndarray  # [4, 4] price, 0 = none
    asks: jnp.ndarray  # [4, 4] price, 0 = none
    tick: jnp.ndarray
    deck: jnp.ndarray
    transfers: jnp.ndarray  # [4, 4] public card-count lower bounds (Ozerov Algorithm 3)
    order: jnp.ndarray  # [4] seats in resolution order
    rank: jnp.ndarray  # [4] each seat's position in `order`
    fv_goal: jnp.ndarray  # [4, 4] P(goal = s) from the initial hand only (FairValue)
    potential: jnp.ndarray  # [4]
    burned: jnp.ndarray
    n_placed: jnp.ndarray  # [4]
    n_accepted: jnp.ndarray  # [4] own quotes taken by someone else
    n_lift: jnp.ndarray  # [4]
    n_hit: jnp.ndarray  # [4]


@struct.dataclass
class Belief:
    """One seat's view of the deck and of card values."""

    posterior: jnp.ndarray  # [12]
    p_goal: jnp.ndarray  # [4]
    eb: jnp.ndarray  # [4] value of buying one more card
    es: jnp.ndarray  # [4] value of the card you would sell
    phi: jnp.ndarray  # cash + posterior value of held cards


@struct.dataclass
class Observation:
    obs: jnp.ndarray  # [4, 69]
    mask: jnp.ndarray  # [4, A] bool
    belief: Belief  # each leaf has a leading seat axis
    ext_ask: jnp.ndarray  # [4, 4] best other-player ask, inf if none
    ext_bid: jnp.ndarray  # [4, 4] best other-player bid, 0 if none


def posterior_from_counts(counts: jnp.ndarray) -> jnp.ndarray:
    """P(deck | known distinct cards) proportional to prod_s C(d_i[s], c[s]) (uniform prior)."""
    c = jnp.clip(counts, 0, 12)
    logp = jnp.take_along_axis(R.LOG_CHOOSE, c[None, :, None], axis=2)[..., 0].sum(axis=1)
    return jax.nn.softmax(logp)


def known_counts(s: State, seat) -> jnp.ndarray:
    """Own current hand plus the publicly known cards of everyone else."""
    others = jnp.where(_EYE[seat][:, None], 0, s.transfers)
    return s.hands[seat] + others.sum(axis=0)


def belief_for_seat(s: State, seat) -> Belief:
    m = posterior_from_counts(known_counts(s, seat))
    hand = s.hands[seat]  # [4]
    g = R.GOAL_ONE_HOT.T  # [4, 12]
    eb = (g * m * R.VALUE_TABLE[:, hand].T).sum(axis=1)
    es = (g * m * R.VALUE_TABLE[:, jnp.maximum(hand - 1, 0)].T).sum(axis=1)
    held = (g * m * R.CUM_VALUE_TABLE[:, hand].T).sum()
    return Belief(m, (g * m).sum(axis=1), eb, es, s.cash[seat] + held)


def external_quotes(s: State) -> tuple[jnp.ndarray, jnp.ndarray]:
    asks = jnp.where(s.asks > 0, s.asks, jnp.inf)
    ext_ask = jnp.where(_EYE[:, :, None], jnp.inf, asks[None]).min(axis=1)
    ext_bid = jnp.where(_EYE[:, :, None], 0.0, s.bids[None]).max(axis=1)
    return ext_ask, ext_bid


def legal_mask(env: EnvConfig, s: State, seat, ext_ask, ext_bid) -> jnp.ndarray:
    prices = env.prices()[None]  # [1, P]
    cash = s.cash[seat]
    own_bid, own_ask = s.bids[seat], s.asks[seat]
    own_ask_inf = jnp.where(own_ask > 0, own_ask, jnp.inf)
    hold = s.hands[seat] > 0
    bid_ok = (prices <= cash) & (prices < ext_ask[seat][:, None]) & (prices < own_ask_inf[:, None])
    ask_ok = hold[:, None] & (prices > ext_bid[seat][:, None]) & (prices > own_bid[:, None])
    lift_ok = jnp.isfinite(ext_ask[seat]) & (ext_ask[seat] <= cash)
    hit_ok = (ext_bid[seat] > 0) & hold
    return jnp.concatenate(
        [
            jnp.ones(1, dtype=bool), bid_ok.ravel(), ask_ok.ravel(),
            own_bid > 0, own_ask > 0, lift_ok, hit_ok,
            jnp.full(env.num_decoys, cash >= 1.0),
        ]
    )


def _obs_for_seat(s: State, seat, b: Belief, ext_ask) -> jnp.ndarray:
    rot = _ROT[seat]
    lift_opp = jnp.where(jnp.isfinite(ext_ask[seat]), jnp.maximum(b.eb - ext_ask[seat], 0.0), 0.0)
    return jnp.concatenate(
        [
            s.hands[seat] / 12.0,  # 4
            s.cash[rot] / R.START_WEALTH,  # 4
            (s.bids[rot] / R.MAX_PRICE).ravel(),  # 16
            (s.asks[rot] / R.MAX_PRICE).ravel(),  # 16
            jnp.array([s.tick / R.NUM_TICKS]),  # 1
            lift_opp / R.MAX_PRICE,  # 4
            b.posterior,  # 12
            (s.transfers[rot[1:]] / 12.0).ravel(),  # 12: what is known of the others
        ]
    ).astype(jnp.float32)


def observe(env: EnvConfig, s: State) -> Observation:
    seats = jnp.arange(4)
    beliefs = jax.vmap(belief_for_seat, (None, 0))(s, seats)
    ext_ask, ext_bid = external_quotes(s)
    obs = jax.vmap(_obs_for_seat, (None, 0, 0, None))(s, seats, beliefs, ext_ask)
    mask = jax.vmap(legal_mask, (None, None, 0, None, None))(env, s, seats, ext_ask, ext_bid)
    return Observation(obs, mask, beliefs, ext_ask, ext_bid)


def privileged_input(s: State, seat: int = 0) -> jnp.ndarray:
    """Critic-only extras: all four hands (rotated) and the true deck. 28 dims."""
    return jnp.concatenate(
        [(s.hands[_ROT[seat]] / 12.0).ravel(), jax.nn.one_hot(s.deck, 12)]
    ).astype(jnp.float32)


def reset(env: EnvConfig, key) -> tuple[State, Observation]:
    k_deck, k_deal, k_order = jax.random.split(key, 3)
    deck = jax.random.randint(k_deck, (), 0, 12)
    cards = jnp.repeat(jnp.arange(4), R.DECKS[deck], total_repeat_length=40)
    dealt = jax.random.permutation(k_deal, cards)[: 4 * R.HAND_SIZE].reshape(4, R.HAND_SIZE)
    hands = jax.nn.one_hot(dealt, 4, dtype=jnp.int32).sum(axis=1)
    order = jax.random.permutation(k_order, 4)
    rank = jnp.argsort(order)

    zeros_f = jnp.zeros((4, 4), jnp.float32)
    zeros_i = jnp.zeros(4, jnp.int32)
    fv_post = jax.vmap(posterior_from_counts)(hands)
    s = State(
        hands=hands,
        init_hands=hands,
        cash=jnp.full(4, R.START_WEALTH - R.ANTE, jnp.float32),
        bids=zeros_f,
        asks=zeros_f,
        tick=jnp.zeros((), jnp.int32),
        deck=deck,
        transfers=jnp.zeros((4, 4), jnp.int32),
        order=order,
        rank=rank,
        fv_goal=fv_post @ R.GOAL_ONE_HOT,
        potential=jnp.zeros(4, jnp.float32),
        burned=jnp.zeros((), jnp.float32),
        n_placed=zeros_i,
        n_accepted=zeros_i,
        n_lift=zeros_i,
        n_hit=zeros_i,
    )
    out = observe(env, s)
    return s.replace(potential=out.belief.phi), out


def _apply_action(env: EnvConfig, s: State, seat, a) -> State:
    P, base = env.num_prices, env.base
    is_bid = (a >= 1) & (a < 1 + 4 * P)
    is_ask = (a >= 1 + 4 * P) & (a < base)
    idx = a - 1
    quote_suit = jnp.where(is_bid, idx // P, (idx - 4 * P) // P)
    price = env.prices()[idx % P]
    op = a - base
    is_cancel_bid = (op >= 0) & (op < 4)
    is_cancel_ask = (op >= 4) & (op < 8)
    is_lift = (op >= 8) & (op < 12)
    is_hit = (op >= 12) & (op < 16)
    is_decoy = op >= 16
    suit = jnp.clip(jnp.where(is_bid | is_ask, quote_suit, op % 4), 0, 3)

    others = jnp.arange(4) != seat
    ask_col, bid_col = s.asks[:, suit], s.bids[:, suit]
    ask_key = jnp.where((ask_col > 0) & others, ask_col * 40.0 + s.rank, jnp.inf)
    bid_key = jnp.where((bid_col > 0) & others, -bid_col * 40.0 + s.rank, jnp.inf)
    best_ask_seat, best_bid_seat = jnp.argmin(ask_key), jnp.argmin(bid_key)
    has_ask, has_bid = jnp.isfinite(ask_key.min()), jnp.isfinite(bid_key.min())
    ask_px, bid_px = ask_col[best_ask_seat], bid_col[best_bid_seat]

    cash_me, hold_me = s.cash[seat], s.hands[seat, suit]
    lift_ok = is_lift & has_ask & (cash_me >= ask_px) & (s.hands[best_ask_seat, suit] > 0)
    hit_ok = is_hit & has_bid & (hold_me > 0) & (s.cash[best_bid_seat] >= bid_px)
    trade = lift_ok | hit_ok

    buyer = jnp.where(lift_ok, seat, best_bid_seat)
    seller = jnp.where(lift_ok, best_ask_seat, seat)
    px = jnp.where(lift_ok, ask_px, bid_px) * trade
    n = trade.astype(jnp.int32)
    hands = s.hands.at[buyer, suit].add(n).at[seller, suit].add(-n)
    cash = s.cash.at[buyer].add(-px).at[seller].add(px)
    transfers = s.transfers.at[buyer, suit].add(n)
    transfers = transfers.at[seller, suit].set(jnp.maximum(transfers[seller, suit] - n, 0))
    maker = jnp.where(lift_ok, best_ask_seat, best_bid_seat)

    # Placement is checked against the book as it stands when this seat acts.
    own_bid, own_ask = s.bids[seat, suit], s.asks[seat, suit]
    ext_ask_px = jnp.where(has_ask, ask_px, jnp.inf)
    ext_bid_px = jnp.where(has_bid, bid_px, 0.0)
    bid_ok = is_bid & (price <= cash_me) & (price < ext_ask_px) & ((own_ask == 0) | (price < own_ask))
    ask_ok = is_ask & (hold_me > 0) & (price > ext_bid_px) & (price > own_bid)
    new_bid = jnp.where(bid_ok, price, jnp.where(is_cancel_bid, 0.0, own_bid))
    new_ask = jnp.where(ask_ok, price, jnp.where(is_cancel_ask, 0.0, own_ask))
    bids = s.bids.at[seat, suit].set(new_bid)
    asks = s.asks.at[seat, suit].set(new_ask)
    bids, asks = jnp.where(trade, 0.0, bids), jnp.where(trade, 0.0, asks)  # Global cancel.

    decoy_ok = is_decoy & (cash_me >= 1.0)
    cash = cash.at[seat].add(-1.0 * decoy_ok)

    return s.replace(
        hands=hands,
        cash=cash,
        bids=bids,
        asks=asks,
        transfers=transfers,
        burned=s.burned + 1.0 * decoy_ok,
        n_placed=s.n_placed.at[seat].add((bid_ok | ask_ok).astype(jnp.int32)),
        n_accepted=s.n_accepted.at[maker].add(n),
        n_lift=s.n_lift.at[seat].add(lift_ok.astype(jnp.int32)),
        n_hit=s.n_hit.at[seat].add(hit_ok.astype(jnp.int32)),
    )


def final_wealth(s: State) -> jnp.ndarray:
    goal = R.GOAL_SUIT[s.deck]
    goal_cards = s.hands[:, goal]
    top = goal_cards == goal_cards.max()
    share = R.BONUS[s.deck] * top / top.sum()
    return s.cash + R.GOAL_CARD_PAYOUT * goal_cards + share


def step(env: EnvConfig, s: State, actions: jnp.ndarray):
    """Resolve one tick. Returns (state, observation, reward[4], done, wealth[4])."""

    def body(state, seat):
        return _apply_action(env, state, seat, actions[seat]), None

    s, _ = jax.lax.scan(body, s, s.order)
    s = s.replace(tick=s.tick + 1)
    done = s.tick >= R.NUM_TICKS
    out = observe(env, s)
    wealth = final_wealth(s)
    # Potential-based shaping with phi(terminal) = 0, so it telescopes to -beta * phi(s0)
    # and leaves the optimal policy unchanged (Ng, Harada & Russell).
    next_phi = jnp.where(done, 0.0, out.belief.phi)
    reward = env.shaping_beta * (next_phi - s.potential)
    reward = reward + jnp.where(done, wealth - R.START_WEALTH, 0.0)
    return s.replace(potential=out.belief.phi), out, reward, done, wealth
