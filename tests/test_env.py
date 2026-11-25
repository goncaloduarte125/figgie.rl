import jax
import jax.numpy as jnp
import numpy as np
import pytest

from figgie import bots, env as E, match
from figgie import rules as R
from figgie.rules import EnvConfig

ENV = EnvConfig()


def new_game(cfg=ENV, seed=0):
    return E.reset(cfg, jax.random.PRNGKey(seed))


def do(s, actions, cfg=ENV):
    return E.step(cfg, s, jnp.asarray(actions))


def setup(s, **kw):
    return s.replace(**{k: jnp.asarray(v, getattr(s, k).dtype) for k, v in kw.items()})


def test_deck_table_goal_and_payout():
    assert R.DECKS.shape == (12, 4)
    assert (R.DECKS.sum(1) == 40).all()
    for i in range(12):
        d = np.asarray(R.DECKS[i])
        assert sorted(d.tolist()) == [8, 10, 10, 12]
        common, goal = int(d.argmax()), int(R.GOAL_SUIT[i])
        assert goal != common and {goal, common} in ({0, 1}, {2, 3})  # Same colour.
        assert d[goal] in (8, 10)
        assert R.BONUS[i] == (120 if d[goal] == 8 else 100)


def test_action_counts_match_spec():
    assert [c.num_actions for c in R.RESOLUTION_SWEEP] == [97, 257, 497, 977]
    assert [c.num_actions for c in R.PADDING_SWEEP] == [257, 497, 977, 1937]
    assert len(R.ALL_SIZES) == 7
    assert np.allclose(EnvConfig(10).prices()[:2], [3, 6])
    assert np.allclose(EnvConfig(120).prices()[:2], [0.25, 0.5])
    for c in R.ALL_SIZES:
        assert np.isclose(c.prices()[-1], 30.0)


def test_reset_deal():
    for seed in range(20):
        s, out = new_game(seed=seed)
        assert (s.hands.sum(1) == 10).all()
        assert (s.hands.sum(0) <= R.DECKS[s.deck]).all()
        assert s.cash.sum() == 1200  # 200 of the 1,400 is in the pot.
        assert out.obs.shape == (4, R.OBS_DIM)
        assert out.mask.shape == (4, ENV.num_actions)
        assert sorted(s.order.tolist()) == [0, 1, 2, 3]


def test_decks_are_uniform():
    decks = jax.vmap(lambda k: E.reset(ENV, k)[0].deck)(jax.random.split(jax.random.PRNGKey(0), 12000))
    counts = np.bincount(np.asarray(decks), minlength=12)
    assert (np.abs(counts - 1000) < 150).all()


def test_mask_at_start():
    s, out = new_game()
    m = out.mask[0]
    assert m[0]
    assert m[1 : 1 + 4 * ENV.num_prices].all()  # All bids are affordable.
    held = np.asarray(s.hands[0]) > 0
    for suit in range(4):
        start = R.act_ask(ENV, suit, 0)
        assert (np.asarray(m[start : start + ENV.num_prices]) == held[suit]).all()
    assert not m[ENV.base : ENV.base + 16].any()  # Nothing to cancel, lift or hit.


def test_lift_trades_at_ask_and_cancels_all_quotes():
    s, _ = new_game()
    hands = np.array(s.hands)
    hands[1, 2] = 3
    bids = np.zeros((4, 4))
    bids[3, 1] = 4
    s = setup(s, hands=hands, bids=bids)
    s, _, _, _, _ = do(s, [0, R.act_ask(ENV, 2, 6), 0, 0])  # Seat 1 asks $7.
    assert s.asks[1, 2] == 7
    cash0, cash1 = float(s.cash[0]), float(s.cash[1])
    h0, h1 = int(s.hands[0, 2]), int(s.hands[1, 2])
    s, _, _, _, _ = do(s, [R.act_lift(ENV, 2), 0, 0, 0])
    assert s.cash[0] == cash0 - 7 and s.cash[1] == cash1 + 7
    assert s.hands[0, 2] == h0 + 1 and s.hands[1, 2] == h1 - 1
    assert (s.bids == 0).all() and (s.asks == 0).all()  # Global cancel, other suits too.
    assert s.n_lift[0] == 1 and s.n_accepted[1] == 1


def test_hit_trades_at_bid():
    s, _ = new_game()
    hands = np.array(s.hands)
    hands[0, 0] = 3
    s = setup(s, hands=hands)
    s, _, _, _, _ = do(s, [0, R.act_bid(ENV, 0, 4), 0, 0])
    s2, _, _, _, _ = do(s, [R.act_hit(ENV, 0), 0, 0, 0])
    assert s2.cash[0] == 305 and s2.cash[1] == 295
    assert s2.hands[0, 0] == 2


def test_lift_takes_best_ask_and_cannot_lift_self():
    s, _ = new_game()
    s = setup(s, hands=np.full((4, 4), 3))
    s, out, _, _, _ = do(s, [R.act_ask(ENV, 0, 19), R.act_ask(ENV, 0, 9), R.act_ask(ENV, 0, 14), 0])
    assert out.ext_ask[0, 0] == 10
    assert out.ext_ask[1, 0] == 15  # Seat 1's own $10 is not external to it.
    s2, _, _, _, _ = do(s, [R.act_lift(ENV, 0), 0, 0, 0])
    assert s2.cash[1] == 310 and s2.cash[0] == 290


def test_one_quote_per_side_per_suit_and_replace():
    s, _ = new_game()
    s, _, _, _, _ = do(s, [R.act_bid(ENV, 1, 2), 0, 0, 0])
    s, _, _, _, _ = do(s, [R.act_bid(ENV, 1, 5), 0, 0, 0])
    assert s.bids[0, 1] == 6
    s, _, _, _, _ = do(s, [R.act_cancel_bid(ENV, 1), 0, 0, 0])
    assert s.bids[0, 1] == 0


def test_crossing_quote_is_illegal_and_a_noop():
    s, _ = new_game()
    s = setup(s, hands=np.full((4, 4), 3))
    s, out, _, _, _ = do(s, [0, R.act_ask(ENV, 0, 4), 0, 0])  # $5 ask.
    assert out.mask[0, R.act_bid(ENV, 0, 3)]  # $4 bid is legal.
    assert not out.mask[0, R.act_bid(ENV, 0, 4)]  # $5 bid would cross.
    s2, _, _, _, _ = do(s, [R.act_bid(ENV, 0, 4), 0, 0, 0])
    assert s2.bids[0, 0] == 0


def test_cannot_ask_without_card_or_bid_without_cash():
    s, _ = new_game()
    hands = np.array(s.hands)
    hands[0, 3] = 0
    s = setup(s, hands=hands, cash=[2.0, 300, 300, 300])
    s, out, _, _, _ = do(s, [R.act_ask(ENV, 3, 4), 0, 0, 0])
    assert s.asks[0, 3] == 0
    assert out.mask[0, R.act_bid(ENV, 0, 1)] and not out.mask[0, R.act_bid(ENV, 0, 2)]
    s, _, _, _, _ = do(s, [R.act_bid(ENV, 0, 2), 0, 0, 0])
    assert s.bids[0, 0] == 0


def test_simultaneous_actions_follow_seat_order():
    s, _ = new_game()
    s = setup(s, hands=np.full((4, 4), 3), order=[2, 0, 1, 3], rank=[1, 2, 0, 3])
    s, _, _, _, _ = do(s, [0, R.act_ask(ENV, 0, 4), 0, 0])
    # Seats 0 and 2 both lift. Seat 2 acts first; the ask is then gone, so seat 0 is a no-op.
    s, _, _, _, _ = do(s, [R.act_lift(ENV, 0), 0, R.act_lift(ENV, 0), 0])
    assert s.cash[2] == 295 and s.cash[0] == 300 and s.cash[1] == 305


def test_price_tie_goes_to_earlier_seat_in_order():
    s, _ = new_game()
    s = setup(s, hands=np.full((4, 4), 3), order=[3, 2, 1, 0], rank=[3, 2, 1, 0])
    s, _, _, _, _ = do(s, [0, R.act_ask(ENV, 0, 4), R.act_ask(ENV, 0, 4), 0])
    s, _, _, _, _ = do(s, [R.act_lift(ENV, 0), 0, 0, 0])
    assert s.cash[2] == 305 and s.cash[1] == 300


@pytest.mark.parametrize("deck_goal_cards,bonus", [(0, 120), (2, 100)])
def test_payout_and_tie_split(deck_goal_cards, bonus):
    s, _ = new_game()
    deck = 0 if bonus == 120 else 1  # Both have goal = clubs (suit 1).
    hands = np.zeros((4, 4), int)
    hands[:, 1] = [3, 3, 2, 0] if bonus == 120 else [4, 4, 2, 0]
    s = setup(s, deck=deck, hands=hands)
    w = np.asarray(E.final_wealth(s))
    per_card = 10 * hands[:, 1]
    expect = 300 + per_card + np.array([bonus / 2, bonus / 2, 0, 0])
    assert np.allclose(w, expect)
    assert np.isclose(w.sum(), 1400)


def test_posterior_prior_and_conditioning():
    uniform = E.posterior_from_counts(jnp.zeros(4, jnp.int32))
    assert np.allclose(uniform, 1 / 12)
    # Eleven spades rule out every deck where spades is not the 12-card suit.
    p = np.asarray(E.posterior_from_counts(jnp.array([11, 0, 0, 0])))
    assert np.allclose(p[3:], 0) and np.isclose(p[:3].sum(), 1)
    # Nine of a suit rules out only the decks with 8 of it.
    p = np.asarray(E.posterior_from_counts(jnp.array([9, 0, 0, 0])))
    assert np.allclose(p[[3, 6, 9]], 0)


def test_posterior_formula_matches_hand_calculation():
    from math import comb

    c = [4, 3, 2, 1]
    w = np.array([np.prod([comb(int(R.DECKS[i, s]), c[s]) for s in range(4)]) for i in range(12)], float)
    assert np.allclose(E.posterior_from_counts(jnp.array(c)), w / w.sum(), atol=1e-5)


def test_card_counting_follows_ozerov_algorithm_3():
    s, _ = new_game()
    hands = np.array(s.hands)
    hands[1, 0], hands[2, 0] = 3, 2
    s = setup(s, hands=hands)
    s, _, _, _, _ = do(s, [0, R.act_ask(ENV, 0, 2), 0, 0])
    s, _, _, _, _ = do(s, [0, 0, R.act_lift(ENV, 0), 0])  # 2 buys from 1.
    assert s.transfers[2, 0] == 1 and s.transfers[1, 0] == 0
    s, _, _, _, _ = do(s, [0, 0, R.act_ask(ENV, 0, 2), 0])
    s, _, _, _, _ = do(s, [0, 0, 0, R.act_lift(ENV, 0)])  # 3 buys from 2.
    assert s.transfers[3, 0] == 1 and s.transfers[2, 0] == 0


def _random_game_states(cfg, games=64, seed=0):
    def tick(carry, _):
        s, out, key = carry
        key, k = jax.random.split(key)
        g = jax.random.gumbel(k, out.mask.shape)
        actions = jnp.argmax(jnp.where(out.mask, g, -jnp.inf), axis=-1)
        s2, out2, r, d, w = jax.vmap(E.step, (None, 0, 0))(cfg, s, actions)
        return (s2, out2, key), (s, out, actions, r, d, w)

    key = jax.random.PRNGKey(seed)
    s, out = jax.vmap(E.reset, (None, 0))(cfg, jax.random.split(key, games))
    (final, _, _), traj = jax.lax.scan(tick, (s, out, key), None, length=R.NUM_TICKS)
    return final, traj


@pytest.mark.parametrize("cfg", [EnvConfig(10), EnvConfig(30), EnvConfig(120), EnvConfig(30, 240)])
def test_invariants_over_random_play(cfg):
    final, (states, outs, _, rewards, dones, wealth) = _random_game_states(cfg)
    # Cards conserved and never negative; hand sizes are consistent.
    assert (states.hands >= 0).all()
    assert (states.hands.sum(axis=(2, 3)) == 40).all()
    # Cash never goes negative.
    assert (states.cash >= 0).all()
    # The true deck stays possible, and public counts stay lower bounds.
    assert (states.transfers <= states.hands).all()
    posterior = np.asarray(outs.belief.posterior)  # [T, G, 4, 12]
    true = np.asarray(states.deck)
    picked = np.take_along_axis(posterior, true[..., None, None].repeat(4, 2), axis=3)
    assert (picked > 0).all()
    assert np.allclose(posterior.sum(-1), 1.0, atol=1e-4)
    # Wealth is conserved, apart from what decoys burn.
    total = np.asarray(wealth[-1]).sum(axis=1) + np.asarray(final.burned)
    assert np.allclose(total, 1400, atol=1e-2)
    # At most one bid and ask per suit is structural; the book is never crossed.
    bids = np.asarray(states.bids).max(axis=2)
    asks = np.where(np.asarray(states.asks) > 0, np.asarray(states.asks), np.inf).min(axis=2)
    # Same-tick placement is checked in order, so a crossed book can't arise across seats.
    assert (bids < asks).all()
    assert (np.asarray(dones).sum(0) == 1).all() and np.asarray(dones)[-1].all()


def test_shaped_rewards_telescope_to_terminal_profit_minus_initial_potential():
    cfg = EnvConfig(30)
    final, (states, _, _, rewards, _, wealth) = _random_game_states(cfg)
    total = np.asarray(rewards).sum(axis=0)
    phi0 = np.asarray(states.potential[0])
    profit = np.asarray(wealth[-1]) - 350
    assert np.allclose(total, profit - cfg.shaping_beta * phi0, atol=0.05)


def test_potential_values_cards_by_belief():
    s, out = new_game()
    # phi = cash + sum_j sum_{k<hand[j]} eb(j, k), checked by hand for seat 0.
    b = jax.tree.map(lambda x: x[0], out.belief)
    expected = float(s.cash[0])
    for j in range(4):
        for k in range(int(s.hands[0, j])):
            expected += float((b.posterior * R.GOAL_ONE_HOT[:, j] * R.VALUE_TABLE[:, k]).sum())
    assert np.isclose(float(b.phi), expected, atol=1e-3)


def test_decoy_costs_one_dollar_and_changes_nothing_else():
    cfg = EnvConfig(30, 240)
    s, _ = new_game(cfg)
    before = s
    s2, out, _, _, _ = do(s, [cfg.num_real_actions + 7, 0, 0, 0], cfg)
    assert s2.cash[0] == before.cash[0] - 1
    assert s2.burned == 1
    assert (s2.hands == before.hands).all() and (s2.bids == 0).all() and (s2.asks == 0).all()
    s3 = setup(s2, cash=[0.5, 300, 300, 300])
    assert not E.observe(cfg, s3).mask[0, cfg.num_real_actions:].any()


def test_decoy_is_strictly_dominated_by_noop():
    cfg = EnvConfig(30, 240)
    s, _ = new_game(cfg)
    _, _, r_noop, _, _ = do(s, [0, 0, 0, 0], cfg)
    _, _, r_decoy, _, _ = do(s, [cfg.num_real_actions, 0, 0, 0], cfg)
    assert np.isclose(r_decoy[0] - r_noop[0], -cfg.shaping_beta)  # Plus the $1 in final wealth.


def test_observation_is_rotated_so_self_is_row_zero():
    s, _ = new_game()
    s = setup(s, cash=[100, 200, 300, 400])
    out = E.observe(ENV, s)
    assert np.allclose(out.obs[1, 4:8] * 350, [200, 300, 400, 100], atol=1e-3)
    assert np.allclose(out.obs[3, 4:8] * 350, [400, 100, 200, 300], atol=1e-3)
    assert np.allclose(out.obs[2, :4] * 12, s.hands[2], atol=1e-3)


def test_observation_has_no_private_leak_from_other_hands():
    """An actor's observation must not change when others' hidden cards are swapped."""
    s, _ = new_game()
    hands = np.array(s.hands)
    hands[1, 0], hands[1, 1] = hands[1, 1], hands[1, 0]
    s2 = setup(s, hands=hands)
    assert np.allclose(E.observe(ENV, s).obs[0], E.observe(ENV, s2).obs[0])


def test_bots_only_produce_valid_action_ids():
    for cfg in (EnvConfig(10), EnvConfig(120), EnvConfig(30, 240)):
        s, out = new_game(cfg)
        acts = bots.all_bot_actions(cfg, jax.random.PRNGKey(0), s, out)
        assert acts.shape == (bots.NUM_BOTS, 4)
        assert ((acts >= 0) & (acts < cfg.num_real_actions)).all()  # Bots never use decoys.


def test_grid_snap_is_conservative():
    cfg = EnvConfig(10)  # $3 step.
    assert bots._bid(cfg, 0, jnp.asarray(7.0)) == R.act_bid(cfg, 0, 1)  # $6
    assert bots._ask(cfg, 0, jnp.asarray(7.0)) == R.act_ask(cfg, 0, 2)  # $9
    assert bots._bid(cfg, 0, jnp.asarray(2.0)) == 0  # Below the grid.
    assert bots._ask(cfg, 0, jnp.asarray(31.0)) == 0  # Above the grid.
    assert bots._bid(cfg, 0, jnp.asarray(50.0)) == R.act_bid(cfg, 0, 9)  # Capped at $30.


def test_match_zero_sum_and_symmetric():
    res = match.play(ENV, (bots.BAYESIAN,) * 4, jax.random.PRNGKey(0), 4096)
    assert np.allclose(res.wealth.sum(1), 1400, atol=1e-2)
    assert np.abs(res.profit.mean(0)).max() < 4.0
    assert np.isclose(res.wins.sum(1).mean(), 1.0)


def test_step_is_jittable_and_deterministic():
    s, _ = new_game()
    actions = jnp.array([1, 2, 3, 4])
    a = jax.jit(lambda st, ac: E.step(ENV, st, ac))(s, actions)
    b = E.step(ENV, s, actions)
    assert np.allclose(a[2], b[2], atol=1e-4)
