"""Where each seat's profit comes from, as an exact accounting identity.

    profit = deal + taker edge + maker edge + bonus shift - burn

deal         what the dealt hand would pay if nobody traded: 10 per goal card, plus the
             seat's share of the majority bonus, minus the ante
edge         per trade, against the card's true payout: the buyer gets 10 * [suit is goal]
             - price, the seller the opposite. Split by who acted (the taker lifts or hits;
             the maker's resting quote is taken) and by counterparty seat
bonus shift  final share of the majority bonus minus the share at the deal
burn         decoy fees

Edges are zero-sum within a trade, and bonus shifts are zero-sum across the table, so the
only leak is burn. The marks use the true goal suit: this is an after-the-fact attribution
for the analyst, not something a seat could compute during the game.
"""
from __future__ import annotations

from typing import Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from . import bots, entmax, env as E
from . import rules as R
from .entmax import HeadConfig
from .networks import Actor, zero_hidden
from .rules import EnvConfig

FIELDS = ("edge_take", "edge_make", "n_take", "n_make", "n_buy", "n_buy_goal", "paid")


def zero_acc() -> dict:
    """edge_* and n_* are [seat, counterparty]; the rest are [seat]."""
    z44, z4 = jnp.zeros((4, 4), jnp.float32), jnp.zeros(4, jnp.float32)
    return {"edge_take": z44, "edge_make": z44, "n_take": z44, "n_make": z44, "n_buy": z4, "n_buy_goal": z4, "paid": z4}


def _bonus_share(hands, deck):
    goal_cards = hands[:, R.GOAL_SUIT[deck]]
    top = goal_cards == goal_cards.max()
    return R.BONUS[deck] * top / top.sum()


def trace_tick(env: EnvConfig, s: E.State, actions, acc: dict):
    """Apply one tick's four actions in resolution order, as `E.step` does, adding each trade to `acc`."""
    goal = R.GOAL_SUIT[s.deck]

    def body(carry, seat):
        state, acc = carry
        nxt = E._apply_action(env, state, seat, actions[seat])
        delta = (nxt.hands - state.hands).sum(axis=1)  # +1 buyer, -1 seller, else 0.
        trade = (delta != 0).any().astype(jnp.float32)
        buyer, seller = jnp.argmax(delta), jnp.argmin(delta)
        suit = jnp.argmax(nxt.hands[buyer] - state.hands[buyer])
        price = nxt.cash[seller] - state.cash[seller]
        is_goal = (suit == goal).astype(jnp.float32)
        buyer_edge = (R.GOAL_CARD_PAYOUT * is_goal - price) * trade
        maker = jnp.where(buyer == seat, seller, buyer)
        taker_edge = jnp.where(buyer == seat, buyer_edge, -buyer_edge)
        acc = {
            "edge_take": acc["edge_take"].at[seat, maker].add(taker_edge),
            "edge_make": acc["edge_make"].at[maker, seat].add(-taker_edge),
            "n_take": acc["n_take"].at[seat, maker].add(trade),
            "n_make": acc["n_make"].at[maker, seat].add(trade),
            "n_buy": acc["n_buy"].at[buyer].add(trade),
            "n_buy_goal": acc["n_buy_goal"].at[buyer].add(trade * is_goal),
            "paid": acc["paid"].at[buyer].add(price * trade),
        }
        return (nxt, acc), None

    (s, acc), _ = jax.lax.scan(body, (s, acc), s.order)
    return acc


_RUNNERS: dict = {}


def _make_runner(env: EnvConfig, seats: tuple, batch: int):
    actor = Actor(env.num_actions)
    policy_seats = [i for i, seat in enumerate(seats) if isinstance(seat, HeadConfig)]

    def one_tick(carry, _, params, alphas):
        s, out, hidden, acc, burn, key = carry
        key, k_bot, k_pol = jax.random.split(key, 3)
        bot_actions = jax.vmap(bots.all_bot_actions, (None, 0, 0, 0))(env, jax.random.split(k_bot, batch), s, out)
        pol_keys = jax.random.split(k_pol, 4)
        actions, new_hidden = [], {}
        for i, seat in enumerate(seats):
            if i in policy_seats:
                h, logits = actor.apply(params[i], hidden[i], out.obs[:, i])
                p = entmax.policy_probs(seat, logits, out.mask[:, i], alphas[i])
                actions.append(entmax.sample(pol_keys[i], p))
                new_hidden[i] = h
            else:
                actions.append(bot_actions[:, seat, i])
        actions = jnp.stack(actions, axis=1)
        acc = jax.vmap(trace_tick, (None, 0, 0, 0))(env, s, actions, acc)
        s2, out2, _, _, wealth = jax.vmap(E.step, (None, 0, 0))(env, s, actions)
        # Decoy fees are the only cash movement that is not a trade.
        is_decoy = (actions >= env.num_real_actions) & (s.cash >= 1.0)
        return (s2, out2, new_hidden, acc, burn + is_decoy, key), wealth

    @jax.jit
    def run(params, alphas, key):
        k_reset, k_play = jax.random.split(key)
        s, out = jax.vmap(E.reset, (None, 0))(env, jax.random.split(k_reset, batch))
        hidden = {i: zero_hidden(batch) for i in policy_seats}
        acc = jax.tree.map(lambda x: jnp.broadcast_to(x, (batch, *x.shape)), zero_acc())
        carry = (s, out, hidden, acc, jnp.zeros((batch, 4), jnp.float32), k_play)
        (s, _, _, acc, burn, _), wealth = jax.lax.scan(
            lambda c, x: one_tick(c, x, params, alphas), carry, None, length=R.NUM_TICKS
        )
        share0 = jax.vmap(_bonus_share)(s.init_hands, s.deck)
        share1 = jax.vmap(_bonus_share)(s.hands, s.deck)
        goal0 = jnp.take_along_axis(s.init_hands, R.GOAL_SUIT[s.deck][:, None, None], axis=2)[..., 0]
        return {
            **acc,
            "profit": wealth[-1] - R.START_WEALTH,
            "deal": R.GOAL_CARD_PAYOUT * goal0 + share0 - R.ANTE,
            "bonus_shift": share1 - share0,
            "burn": burn,
        }

    return run


def play_attributed(
    env: EnvConfig, seats: Sequence, key, n_games: int, params: Optional[dict] = None,
    alphas: Optional[dict] = None, batch: int = 4096,
) -> dict:
    """Play `n_games` and return per-game, per-seat attribution arrays (leading axis: games)."""
    seats = tuple(seats)
    batch = min(batch, n_games)
    cache_key = (env, seats, batch)
    if cache_key not in _RUNNERS:
        _RUNNERS[cache_key] = _make_runner(env, seats, batch)
    alphas = {i: jnp.asarray(a, jnp.float32) for i, a in (alphas or {}).items()}
    parts, done = [], 0
    while done < n_games:
        key, sub = jax.random.split(key)
        parts.append(jax.tree.map(np.asarray, _RUNNERS[cache_key](params or {}, alphas, sub)))
        done += batch
    return {k: np.concatenate([p[k] for p in parts])[:n_games] for k in parts[0]}


def residual(a: dict) -> np.ndarray:
    """profit minus the sum of its parts, per game and seat. Zero up to float error."""
    parts = a["deal"] + a["edge_take"].sum(-1) + a["edge_make"].sum(-1) + a["bonus_shift"] - a["burn"]
    return a["profit"] - parts


def by_group(a: dict, group_a: Sequence[int]) -> dict:
    """Per-seat means for the seats in `group_a` (A) and the rest (B), in dollars per game.

    `*_vs_other` counts trades against the other group only; trades inside a group net to
    zero across its seats, so they cannot move the group's mean.
    """
    in_a = np.zeros(4, bool)
    in_a[list(group_a)] = True
    out = {}
    for name, mine in (("a", in_a), ("b", ~in_a)):
        if not mine.any():
            continue
        other = ~mine
        seat_mean = lambda x: float(x[:, mine].mean())
        cross = lambda x: float(x[:, mine][:, :, other].sum(-1).mean()) if other.any() else 0.0
        n_buy = a["n_buy"][:, mine].sum()
        out[name] = {
            "seats": int(mine.sum()),
            "profit": seat_mean(a["profit"]),
            "profit_se": float(a["profit"][:, mine].mean(1).std() / np.sqrt(len(a["profit"]))),
            "deal": seat_mean(a["deal"]),
            "taker_edge": seat_mean(a["edge_take"].sum(-1)),
            "maker_edge": seat_mean(a["edge_make"].sum(-1)),
            "taker_edge_vs_other": cross(a["edge_take"]),
            "maker_edge_vs_other": cross(a["edge_make"]),
            "bonus_shift": seat_mean(a["bonus_shift"]),
            "burn": seat_mean(a["burn"]),
            "takes": seat_mean(a["n_take"].sum(-1)),
            "makes": seat_mean(a["n_make"].sum(-1)),
            "takes_vs_other": cross(a["n_take"]),
            "makes_vs_other": cross(a["n_make"]),
            "buy_goal_frac": float(a["n_buy_goal"][:, mine].sum() / max(n_buy, 1)),
            "mean_price_paid": float(a["paid"][:, mine].sum() / max(n_buy, 1)),
        }
    out["max_abs_residual"] = float(np.abs(residual(a)).max())
    return out
