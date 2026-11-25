"""The attribution must be an identity, and its replay of a tick must match the env's."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from figgie import attribution as A, bots, env as E
from figgie.rules import EnvConfig


def _random_legal(key, mask):
    return jnp.argmax(jnp.where(mask, jax.random.gumbel(key, mask.shape), -jnp.inf), axis=-1)


@pytest.mark.parametrize("decoys", [0, 40])
def test_trace_matches_env_and_cash_reconciles(decoys):
    """Replaying each action must reproduce every trade: cash moves only by trades and decoy fees."""
    env = EnvConfig(10, decoys)
    key = jax.random.PRNGKey(decoys)
    s, out = E.reset(env, key)

    @jax.jit
    def tick(carry, sub):
        s, out, acc, burn = carry
        # Bayesian quotes get taken; random legal actions add hits, lifts and decoys.
        bot = bots.all_bot_actions(env, sub, s, out)[bots.BAYESIAN]
        actions = jnp.where(jnp.arange(4) < 2, bot, _random_legal(sub, out.mask))
        acc = A.trace_tick(env, s, actions, acc)
        burn = burn + ((actions >= env.num_real_actions) & (s.cash >= 1.0))
        s, out, _, _, _ = E.step(env, s, actions)
        return (s, out, acc, burn), None

    (s, out, acc, burn), _ = jax.lax.scan(tick, (s, out, A.zero_acc(), jnp.zeros(4)), jax.random.split(key, 60))
    trades = float(acc["n_take"].sum())
    assert trades > 0
    assert trades == float(s.n_lift.sum() + s.n_hit.sum())
    np.testing.assert_allclose(acc["n_take"].sum(1), s.n_lift + s.n_hit)
    np.testing.assert_allclose(acc["n_make"].sum(1), s.n_accepted)
    np.testing.assert_allclose(burn.sum(), s.burned)
    # Each trade is zero-sum between its two seats.
    np.testing.assert_allclose(acc["edge_take"], -acc["edge_make"].T, atol=1e-4)


@pytest.mark.parametrize("decoys", [0, 40])
def test_parts_sum_to_profit(decoys):
    env = EnvConfig(10, decoys)
    seats = (bots.BAYESIAN, bots.RANDOM, bots.FAIRVALUE, bots.MARKETMAKER)
    a = A.play_attributed(env, seats, jax.random.PRNGKey(1), 64)
    assert np.abs(A.residual(a)).max() < 1e-2
    assert a["n_take"].sum() > 0
    np.testing.assert_allclose(a["bonus_shift"].sum(1), 0.0, atol=1e-3)
    groups = A.by_group(a, [0])
    assert groups["a"]["seats"] == 1 and groups["b"]["seats"] == 3
    # One group's edge against the other is the other's loss.
    cross_a = groups["a"]["taker_edge_vs_other"] + groups["a"]["maker_edge_vs_other"]
    cross_b = groups["b"]["taker_edge_vs_other"] + groups["b"]["maker_edge_vs_other"]
    assert abs(cross_a + 3 * cross_b) < 1e-3
