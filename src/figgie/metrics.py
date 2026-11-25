"""Phase 5 measurements on a frozen policy, always with the sampled policy.

value_band       H2: support interval vs fair value of one more card
leakage          H3: quote-history probe vs public-posterior probe
behaviour        spread, inventory, trades per game, acceptance
Exploitability (H4) lives in scripts/best_response.py; support and recovery (H5) are
logged every update by ppo.train.
"""
from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import bots, env as E
from . import match as M
from . import rules as R
from .entmax import SOFTMAX_SUPPORT_THRESHOLD, HeadConfig
from .rules import EnvConfig

# ---------------------------------------------------------------- fair value


def sample_fair_values(key, hands_me, known_others, others_total, posterior, n_deals: int = 1000):
    """Fair value of one more card of each suit, for one seat in one state.

    Draws decks from the posterior, deals the unseen cards to the others' hidden slots,
    and averages the change in this seat's payout from holding one extra card, with the
    other hands fixed. hands_me [4]; known_others [3, 4]; others_total [3]; posterior [12].
    """

    def one_deal(k):
        k_deck, k_perm = jax.random.split(k)
        safe = jnp.where(posterior > 0, posterior, 1.0)
        deck = jax.random.categorical(k_deck, jnp.where(posterior > 0, jnp.log(safe), -jnp.inf))
        unseen = jnp.maximum(R.DECKS[deck] - hands_me - known_others.sum(0), 0)
        n_unseen = unseen.sum()
        cards = jnp.repeat(jnp.arange(4), unseen, total_repeat_length=40)
        # Shuffle only the n_unseen real entries; the padding sorts to the end.
        noise = jax.random.uniform(k_perm, (40,)) + 2.0 * (jnp.arange(40) >= n_unseen)
        cards = cards[jnp.argsort(noise)]
        hidden = jnp.maximum(others_total - known_others.sum(1), 0)
        owner = jnp.repeat(jnp.arange(3), hidden, total_repeat_length=40)
        valid = jnp.arange(40) < jnp.minimum(n_unseen, hidden.sum())
        goal = R.GOAL_SUIT[deck]
        is_goal = (cards == goal) & valid
        other_goal = known_others[:, goal] + jnp.stack([(is_goal & (owner == p)).sum() for p in range(3)])
        top_others = other_goal.max()
        ties = (other_goal == top_others).sum()
        mine = hands_me[goal]
        bonus = R.BONUS[deck]

        def share(cards_held):
            return jnp.where(
                cards_held > top_others, bonus, jnp.where(cards_held == top_others, bonus / (ties + 1), 0.0)
            )

        gain = R.GOAL_CARD_PAYOUT + share(mine + 1) - share(mine)
        return jax.nn.one_hot(goal, 4) * gain

    return jax.vmap(one_deal)(jax.random.split(key, n_deals)).mean(axis=0)


# ---------------------------------------------------------------- value band (H2)


def _band_for_side(env: EnvConfig, side_probs, is_softmax):
    """side_probs [..., 4, P] -> (low, high) price per suit; NaN where a suit is never quoted."""
    prices = env.prices()
    mass = side_probs.sum(axis=-1, keepdims=True)
    cond = side_probs / jnp.maximum(mass, 1e-12)
    has = mass[..., 0] > 0
    if is_softmax:  # Central 95% of mass.
        cdf = jnp.cumsum(cond, axis=-1)
        low_idx = jnp.argmax(cdf >= 0.025, axis=-1)
        high_idx = jnp.argmax(cdf >= 0.975, axis=-1)
    else:  # Exact support.
        on = cond > 0
        low_idx = jnp.argmax(on, axis=-1)
        high_idx = env.num_prices - 1 - jnp.argmax(on[..., ::-1], axis=-1)
    return jnp.where(has, prices[low_idx], jnp.nan), jnp.where(has, prices[high_idx], jnp.nan)


def value_band(env: EnvConfig, head: HeadConfig, params, alpha, key, n_games=256, tick_every=24, n_deals=1000, opponents=M.FIXED_POOL) -> dict:
    """Support interval vs fair value at regular ticks. Softmax uses its 95%-mass interval."""
    # Truncated softmax has exact zeros, so its band is its support, like entmax.
    is_softmax = head.top_p == 0 and (head.mode == "softmax" or float(alpha) < 1.001)
    P = env.num_prices

    def recorder(s, out, actions, probs):
        p = probs[0]
        bid_probs = p[:, 1 : 1 + 4 * P].reshape(-1, 4, P)
        ask_probs = p[:, 1 + 4 * P : env.base].reshape(-1, 4, P)
        bid_lo, bid_hi = _band_for_side(env, bid_probs, is_softmax)
        ask_lo, ask_hi = _band_for_side(env, ask_probs, is_softmax)
        known = jnp.stack([s.transfers[:, q] for q in (1, 2, 3)], axis=1)
        return {
            "bid_lo": bid_lo, "bid_hi": bid_hi, "ask_lo": ask_lo, "ask_hi": ask_hi,
            "hand": s.hands[:, 0], "known": known, "others_total": s.hands[:, 1:].sum(axis=2),
            "posterior": out.belief.posterior[:, 0],
            "tick": s.tick,
        }

    k_play, k_deals = jax.random.split(key)
    res = M.play(env, (head, *opponents), k_play, n_games, {0: params}, {0: alpha}, _cached_recorder(recorder, env, head, float(alpha)))
    rec = res.records
    ticks = np.arange(0, R.NUM_TICKS, tick_every)
    rec = {k: np.asarray(v)[ticks] for k, v in rec.items()}  # [ticks, games, ...]

    flat = lambda x: jnp.asarray(x.reshape(-1, *x.shape[2:]))
    fv = jax.jit(
        jax.vmap(lambda k, h, kn, o, m: sample_fair_values(k, h, kn, o, m, n_deals))
    )(jax.random.split(k_deals, len(ticks) * n_games), flat(rec["hand"]), flat(rec["known"]), flat(rec["others_total"]), flat(rec["posterior"]))
    fv = np.asarray(fv).reshape(len(ticks), n_games, 4)

    # The band runs from the lowest bid to the highest ask the policy could quote.
    band_lo = np.fmin(rec["bid_lo"], rec["ask_lo"])
    band_hi = np.fmax(rec["bid_hi"], rec["ask_hi"])
    width = band_hi - band_lo
    mid = 0.5 * (band_lo + band_hi)
    has_band = np.isfinite(width)
    in_range = fv <= R.MAX_PRICE  # Fair values off the grid can't be bracketed by any quote.
    usable = has_band & in_range
    covered = (fv >= band_lo) & (fv <= band_hi)
    post = rec["posterior"]
    entropy = -(np.where(post > 0, post * np.log(np.where(post > 0, post, 1.0)), 0.0)).sum(axis=-1)

    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else float("nan")

    entropy_rep = np.repeat(entropy[..., None], 4, axis=2)
    return {
        "coverage": float(covered[usable].mean()) if usable.any() else float("nan"),
        "fv_mid_corr": corr(fv[usable], mid[usable]),
        "mean_width": float(width[has_band].mean()) if has_band.any() else float("nan"),
        "width_vs_posterior_entropy_corr": corr(entropy_rep[has_band], width[has_band]),
        "ticks": ticks.tolist(),
        "width_by_tick": [float(np.nanmean(width[i])) if has_band[i].any() else float("nan") for i in range(len(ticks))],
        "coverage_by_tick": [float(covered[i][usable[i]].mean()) if usable[i].any() else float("nan") for i in range(len(ticks))],
        "entropy_by_tick": entropy.mean(axis=1).tolist(),
        "fair_value_off_grid_frac": float((~in_range).mean()),
    }


_RECORDERS: dict = {}


def _cached_recorder(fn, *key):
    """Reuse one function object per configuration, so match.play's jit cache hits."""
    return _RECORDERS.setdefault((fn.__qualname__, *key), fn)


# ---------------------------------------------------------------- leakage (H3)


class _ProbeNet(nn.Module):
    hidden: int = 64

    @nn.compact
    def __call__(self, x):
        x = nn.relu(nn.Dense(self.hidden)(x))
        h = jnp.zeros((x.shape[0], self.hidden))
        _, out = nn.scan(
            nn.GRUCell,
            variable_broadcast="params",
            split_rngs={"params": False},
            in_axes=1,
            out_axes=1,
        )(features=self.hidden)(h, x)
        return nn.Dense(4)(out), nn.Dense(4 * 13)(out).reshape(*out.shape[:2], 4, 13)


def collect_quote_history(env: EnvConfig, seats, key, n_games, params=None, alphas=None, seat=0, downsample=4):
    """Returns uint8 quote features, float16 public posterior, goal suit and initial hand.

    Quotes and trades are kept for one target seat. The public posterior uses public
    transfers only, not the target's hand, so it is what any outside observer could work out.
    """

    def recorder(s, out, actions, probs):
        public = jax.vmap(E.posterior_from_counts)(s.transfers.sum(axis=1))
        return {
            "quotes": jnp.concatenate([s.bids[:, seat], s.asks[:, seat]], axis=1),  # [N, 8]
            "hand": s.hands[:, seat],
            "public": public,
            "deck": s.deck,
            "init_hand": s.init_hands[:, seat],
        }

    rec = M.play(env, seats, key, n_games, params, alphas, _cached_recorder(recorder, env, tuple(seats), seat), batch=2048).records
    quotes = np.asarray(rec["quotes"])  # [T, G, 8]
    hand = np.asarray(rec["hand"]).astype(np.int16)  # [T, G, 4]
    bought = np.clip(np.diff(hand, axis=0, prepend=hand[:1]), 0, 1)
    sold = np.clip(-np.diff(hand, axis=0, prepend=hand[:1]), 0, 1)
    # Quarter-dollar steps fit a byte. Trades between kept ticks are summed, not dropped.
    x_quotes = (quotes * 4).astype(np.uint8)
    T = quotes.shape[0]
    keep = np.arange(0, T, downsample)
    groups = np.minimum(np.arange(T) // downsample, len(keep) - 1)
    trades = np.zeros((len(keep), quotes.shape[1], 8), np.uint8)
    np.add.at(trades, groups, np.concatenate([bought, sold], axis=2).astype(np.uint8))
    x = np.concatenate([x_quotes[keep], trades], axis=2).swapaxes(0, 1)  # [G, T', 16]
    public = np.asarray(rec["public"])[keep].swapaxes(0, 1).astype(np.float16)
    deck = np.asarray(rec["deck"])[0]
    return {
        "x": x,
        "public": public,
        "goal": np.asarray(R.GOAL_SUIT)[deck],
        "init_hand": np.asarray(rec["init_hand"])[0],
    }


def _scale_quote_features(x):
    return np.concatenate([x[..., :8].astype(np.float32) / 120.0, x[..., 8:].astype(np.float32)], axis=-1)


def train_probe(x, goal, hand, key, steps=2000, batch=512, lr=1e-3, holdout=0.2) -> dict:
    """GRU probe: goal suit and per-suit own initial hand count. Scored on a held-out split.

    Trains for a fixed number of gradient steps, so probe strength does not depend on dataset size.
    """
    n = x.shape[0]
    n_test = max(int(n * holdout), 1)
    rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2**31 - 1)))
    perm = rng.permutation(n)
    test, tr = perm[:n_test], perm[n_test:]
    batch = min(batch, len(tr))
    net = _ProbeNet()
    tick_axis = x.shape[1]
    params = net.init(key, jnp.zeros((2, tick_axis, x.shape[2])))
    opt = optax.adam(lr)
    state = opt.init(params)

    def loss_fn(p, xb, gb, hb):
        goal_logits, hand_logits = net.apply(p, xb)
        # Every tick predicts, so the probe learns from partial history as well.
        gl = optax.softmax_cross_entropy_with_integer_labels(
            goal_logits, jnp.broadcast_to(gb[:, None], goal_logits.shape[:2])
        ).mean()
        hl = optax.softmax_cross_entropy_with_integer_labels(
            hand_logits, jnp.broadcast_to(hb[:, None, :], hand_logits.shape[:3])
        ).mean()
        return gl + hl

    @jax.jit
    def step(p, s, xb, gb, hb):
        loss, grads = jax.value_and_grad(loss_fn)(p, xb, gb, hb)
        updates, s = opt.update(grads, s)
        return optax.apply_updates(p, updates), s, loss

    @jax.jit
    def predict(p, xb):
        g, h = net.apply(p, xb)
        return jnp.argmax(g[:, -1], -1), jnp.argmax(h[:, -1], -1)

    done = 0
    while done < steps:
        order = rng.permutation(tr)
        for i in range(0, len(order) - batch + 1, batch):
            if done >= steps:
                break
            idx = order[i : i + batch]
            params, state, _ = step(params, state, jnp.asarray(x[idx]), jnp.asarray(goal[idx]), jnp.asarray(hand[idx]))
            done += 1

    goal_hits, hand_hits, count = 0, 0.0, 0
    for i in range(0, len(test), 2048):
        idx = test[i : i + 2048]
        g, h = predict(params, jnp.asarray(x[idx]))
        goal_hits += int((np.asarray(g) == goal[idx]).sum())
        hand_hits += float((np.asarray(h) == hand[idx]).mean(axis=1).sum())
        count += len(idx)
    return {"goal_acc": goal_hits / count, "hand_acc": hand_hits / count, "n_test": count}


def leakage(data: dict, key, steps: int = 2000) -> dict:
    """Quote probe accuracy minus public-posterior probe accuracy, for goal and own hand."""
    k1, k2 = jax.random.split(key)
    quote = train_probe(_scale_quote_features(data["x"]), data["goal"], data["init_hand"], k1, steps)
    public = train_probe(data["public"].astype(np.float32), data["goal"], data["init_hand"], k2, steps)
    return {
        "quote": quote,
        "public": public,
        "goal_leak": quote["goal_acc"] - public["goal_acc"],
        "hand_leak": quote["hand_acc"] - public["hand_acc"],
    }


# ---------------------------------------------------------------- behaviour


def behaviour(env: EnvConfig, head: HeadConfig, params, alpha, key, n_games=2048, opponents=M.FIXED_POOL) -> dict:
    """Quoted spread, inventory per suit, trades per game, quote acceptance rate."""

    def recorder(s, out, actions, probs):
        two_sided = (s.bids[:, 0] > 0) & (s.asks[:, 0] > 0)
        spread = jnp.where(two_sided, s.asks[:, 0] - s.bids[:, 0], 0.0)
        return {
            "spread_sum": spread.sum(axis=1),
            "spread_n": two_sided.sum(axis=1),
            "support": (probs[0] > jnp.where(head.mode == "softmax" and head.top_p == 0, SOFTMAX_SUPPORT_THRESHOLD, 0.0)).sum(axis=-1),
        }

    res = M.play(env, (head, *opponents), key, n_games, {0: params}, {0: alpha}, _cached_recorder(recorder, env, head))
    rec = res.records
    n = np.asarray(rec["spread_n"]).sum()
    s = res.summary(0)
    return {
        **s,
        "spread": float(np.asarray(rec["spread_sum"]).sum() / max(n, 1)),
        "trades_per_game": float((res.n_lift + res.n_hit).sum(axis=1).mean()),
        "own_trades_per_game": float((res.n_lift[:, 0] + res.n_hit[:, 0] + res.n_accepted[:, 0]).mean()),
        "quotes_per_game": float(res.n_placed[:, 0].mean()),
        "support_eval": float(np.asarray(rec["support"]).mean()),
    }
