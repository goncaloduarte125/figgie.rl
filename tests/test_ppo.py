import jax
import jax.numpy as jnp
import numpy as np
import pytest

from figgie import bc as BC
from figgie import bots, ppo
from figgie import rules as R
from figgie.config import TrainConfig
from figgie.entmax import ARMS
from figgie.rules import EnvConfig


def tiny(arm="softmax", **kw):
    args = dict(
        env=EnvConfig(10), head=ARMS[arm], num_envs=64, rollout=64, bptt=16, opp_groups=4, epochs=2,
        minibatches=4, total_steps=64 * 64 * 6, snapshot_warmup=2, snapshot_every=2, pool_size=3,
        bc_games=8, bc_epochs=1, bc_batch=4, eval_every=0, final_eval_games=64, swap_at_frac=0.5,
    )
    args.update(kw)
    return TrainConfig(**args)


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_training_runs_and_stays_finite_for_every_arm(arm):
    state, final, history = ppo.train(tiny(arm), None, verbose=False)
    assert all(bool(jnp.isfinite(x).all()) for x in jax.tree.leaves(state))
    updates = [h for h in history if h["type"] == "update"]
    assert len(updates) == 6
    for u in updates:
        for k in ("pg_loss", "vf_loss", "entropy", "tv", "kl_shared", "support"):
            assert np.isfinite(u[k]), (arm, k, u[k])
    assert updates[-1]["pool_size"] > 0
    assert updates[-1]["swapped"] and not updates[0]["swapped"]


def test_gae_handles_terminal_and_bootstrap():
    cfg = tiny(gae_lambda=0.5)
    traj = ppo.Transition(
        obs=None, mask=None, critic_in=None, hidden=None, done_prev=None, action=None, prob=None,
        value=jnp.array([[1.0], [2.0], [3.0]]),
        reward=jnp.array([[1.0], [1.0], [1.0]]),
        done=jnp.array([[False], [True], [False]]),
    )
    adv, ret = ppo.compute_gae(cfg, traj, jnp.array([10.0]))
    # t=2: 1 + 10 - 3 = 8. t=1 is terminal: 1 + 0 - 2 = -1, no carry. t=0: 1 + 2 - 1 + .5 * -1 = 1.5.
    assert np.allclose(adv[:, 0], [1.5, -1.0, 8.0])
    assert np.allclose(ret, adv + traj.value)


def test_groups_are_staggered_and_reset_together():
    cfg = tiny(num_envs=64, rollout=64, opp_groups=4)
    pool = ppo._new_pool(cfg, ppo.Actor(cfg.env.num_actions).init(jax.random.PRNGKey(0), ppo.zero_hidden(1), jnp.zeros((1, R.OBS_DIM))))
    carry = ppo.init_carry(cfg, jax.random.PRNGKey(1), pool, 0.3, ppo.UNIFORM_ZOO)
    ticks = np.asarray(carry.state.tick).reshape(4, 16)
    assert (ticks == ticks[:, :1]).all()
    assert ticks[:, 0].tolist() == [0, 60, 120, 180]


def test_empty_pool_forces_heuristics_and_pfsp_prefers_strong_opponents():
    kinds = ppo._sample_kinds(jax.random.PRNGKey(0), (1000, 3), 0.3, ppo.UNIFORM_ZOO, jnp.asarray(0))
    assert (kinds != ppo.POLICY_SEAT).all()
    kinds = ppo._sample_kinds(jax.random.PRNGKey(0), (10000, 3), 0.3, ppo.UNIFORM_ZOO, jnp.asarray(5))
    assert abs(float((kinds != ppo.POLICY_SEAT).mean()) - 0.3) < 0.02

    cfg = tiny(pool_size=4)
    params = {"x": jnp.zeros(1)}
    pool = ppo._new_pool(cfg, params)
    for _ in range(3):
        pool = ppo.add_snapshot(pool, params, 1.0, 4)
    assert int(pool.size) == 3
    pool = pool.replace(win_rate=jnp.array([0.9, 0.5, 0.0, 0.0]))
    picks = np.bincount(np.asarray(ppo._sample_active(jax.random.PRNGKey(0), 20000, pool, 2.0)), minlength=4)
    assert picks[3] == 0  # Never an empty slot.
    # Weights are (1 - w)^2: 0.01, 0.25, 1.
    total = 0.01 + 0.25 + 1.0
    assert np.allclose(picks[:3] / 20000, np.array([0.01, 0.25, 1.0]) / total, atol=0.02)


def test_checkpoints_are_written_with_every_snapshot(tmp_path):
    """Phase 0: snapshot_warmup = 2 and snapshot_every = 2 over 6 updates snapshot at 2, 4, 6."""
    cfg = tiny(checkpoint_every=1, swap_at_frac=None)
    ppo.train(cfg, str(tmp_path), verbose=False)
    assert sorted(p.name for p in tmp_path.glob("ck_*.pkl")) == ["ck_0002.pkl", "ck_0004.pkl", "ck_0006.pkl"]
    ck = ppo.load_checkpoint(tmp_path / "ck_0004.pkl")
    assert ck["update"] == 4 and ck["snapshots"] == 2
    assert ck["env_steps"] == 4 * cfg.steps_per_update
    # Same payload as final.pkl, so best_response.py --checkpoint reads it unchanged.
    assert set(ck) >= {"params", "alpha", "config"}
    assert all(bool(np.isfinite(x).all()) for x in jax.tree.leaves(ck["params"]))
    final = ppo.load_checkpoint(tmp_path / "final.pkl")
    assert jax.tree.structure(ck["params"]) == jax.tree.structure(final["params"])


def test_checkpoint_stride_and_the_best_response_fallback(tmp_path):
    """A stride skips snapshots; with no snapshots to pace it, the cadence is in updates."""
    ppo.train(tiny(checkpoint_every=2, swap_at_frac=None), str(tmp_path / "sp"), verbose=False)
    assert sorted(p.name for p in (tmp_path / "sp").glob("ck_*.pkl")) == ["ck_0004.pkl"]

    ppo.train(
        tiny(checkpoint_every=1, swap_at_frac=None), str(tmp_path / "br"),
        fixed_bots=(bots.RANDOM,) * 3, use_bc=False, verbose=False,
    )
    assert sorted(p.name for p in (tmp_path / "br").glob("ck_*.pkl")) == [
        "ck_0002.pkl", "ck_0004.pkl", "ck_0006.pkl"
    ]


def test_checkpointing_does_not_change_the_trajectory():
    """Saving consumes no randomness, so sp0 must reproduce the main grid's cells."""
    off = ppo.train(tiny(swap_at_frac=None), None, verbose=False)[2]
    on = ppo.train(tiny(checkpoint_every=1, swap_at_frac=None), None, verbose=False)[2]
    keys = ("train_profit", "pg_loss", "entropy", "support")
    for a, b in zip(off, on):
        assert a["type"] == b["type"]
        for k in keys:
            assert a.get(k) == b.get(k), (k, a.get(k), b.get(k))


def test_pfsp_state_is_logged_per_update():
    cfg = tiny(swap_at_frac=None, pool_size=3)
    _, _, history = ppo.train(cfg, None, verbose=False)
    updates = [h for h in history if h["type"] == "update"]
    # Snapshots are taken after the record is written, so the pool lags by one update.
    assert [u["pool_size"] for u in updates] == [0, 0, 1, 1, 2, 2]
    for u in updates:
        for k in ("pool_win_rate", "pool_alphas", "pool_games"):
            assert len(u[k]) == u["pool_size"], (k, u)
        assert 0 <= u["pool_next_slot"] < cfg.pool_size
        assert all(0.0 <= w <= 1.0 for w in u["pool_win_rate"])
        assert all(g >= 0 for g in u["pool_games"])


def test_pool_is_circular():
    cfg = tiny(pool_size=2)
    pool = ppo._new_pool(cfg, {"x": jnp.zeros(1)})
    for v in (1.0, 2.0, 3.0):
        pool = ppo.add_snapshot(pool, {"x": jnp.array([v])}, v, 2)
    assert int(pool.size) == 2
    assert pool.params["x"][:, 0].tolist() == [3.0, 2.0]


@pytest.mark.parametrize("arm", ["softmax", "entmax15", "sparsemax"])
def test_bc_reduces_loss_and_learns_the_expert(arm):
    cfg = tiny(arm, bc_games=64, bc_epochs=8, bc_batch=16)
    actor = ppo.Actor(cfg.env.num_actions)
    params = actor.init(jax.random.PRNGKey(0), ppo.zero_hidden(1), jnp.zeros((1, R.OBS_DIM)))
    _, hist = BC.pretrain(cfg, params, jax.random.PRNGKey(1))
    assert hist[-1]["loss"] < hist[0]["loss"]


def test_bc_targets_are_always_legal():
    cfg = tiny(bc_games=16)
    obs, mask, target = BC.collect(cfg, jax.random.PRNGKey(0))
    assert jnp.take_along_axis(mask, target[..., None], axis=-1).all()


def test_ppo_learns_to_beat_a_trivial_opponent_better_than_it_starts():
    """End-to-end sanity without BC: profit against NoOp-free Random must rise."""
    cfg = tiny(
        env=EnvConfig(10), num_envs=256, rollout=64, bptt=16, opp_groups=4, minibatches=4, epochs=4,
        total_steps=256 * 64 * 40, lr=1e-3, bc_games=0, swap_at_frac=None, final_eval_games=512,
    )
    _, final, hist = ppo.train(cfg, None, fixed_bots=(bots.RANDOM,) * 3, use_bc=False, verbose=False)
    early = np.mean([h["train_profit"] for h in hist if h["type"] == "update"][:5])
    late = np.mean([h["train_profit"] for h in hist if h["type"] == "update"][-5:])
    assert late > early + 10, (early, late)


def _league(tmp_path, cfg, arms=("softmax", "entmax15", "sparsemax")):
    """One random-init checkpoint per arm, saved in final.pkl format."""
    paths = []
    for i, arm in enumerate(arms):
        c = TrainConfig(**{**cfg.__dict__, "head": ARMS[arm]})
        params = ppo.Actor(cfg.env.num_actions).init(jax.random.PRNGKey(10 + i), ppo.zero_hidden(1), jnp.zeros((1, R.OBS_DIM)))
        path = tmp_path / arm / "final.pkl"
        ppo._save(path, params, ARMS[arm].alpha_start, c)
        paths.append(path)
    return paths


def test_league_slots_survive_snapshots_and_are_drawn_uniformly(tmp_path):
    cfg = tiny(pool_size=2)
    league = ppo.load_league(_league(tmp_path, cfg), cfg.env)
    assert list(league[1]) == [1.0, 1.5, 2.0]
    params = ppo.Actor(cfg.env.num_actions).init(jax.random.PRNGKey(0), ppo.zero_hidden(1), jnp.zeros((1, R.OBS_DIM)))
    pool = ppo._new_pool(cfg, params, league)
    before = jax.tree.map(lambda x: np.asarray(x[2:]), pool.params)
    for _ in range(5):
        pool = ppo.add_snapshot(pool, params, 1.0, cfg.pool_size)
    assert int(pool.size) == 2 and pool.win_rate.shape == (5,)
    after = jax.tree.map(lambda x: np.asarray(x[2:]), pool.params)
    assert all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves(before), jax.tree.leaves(after)))
    picks = np.bincount(np.asarray(ppo._sample_active(jax.random.PRNGKey(1), 30000, pool, 2.0, 2, 0.5)), minlength=5)
    assert abs(picks[2:].sum() / 30000 - 0.5) < 0.02
    assert np.allclose(picks[2:] / picks[2:].sum(), 1 / 3, atol=0.02)  # Uniform, not PFSP.


def test_league_takes_policy_seats_before_the_first_snapshot():
    league_seat = jnp.asarray([[True]] * 5000 + [[False]] * 5000)
    kinds = ppo._sample_kinds(jax.random.PRNGKey(0), (10000, 3), 0.3, ppo.UNIFORM_ZOO, jnp.asarray(0), league_seat)
    policy = np.asarray(kinds == ppo.POLICY_SEAT)
    assert abs(policy[:5000].mean() - 0.7) < 0.02
    assert not policy[5000:].any()  # No snapshot yet, so a group playing the ring gets bots.


def test_mixed_snapshot_alphas_are_drawn_without_moving_the_jax_stream():
    plain = ppo.train(tiny(swap_at_frac=None), None, verbose=False)[2]
    mixed = ppo.train(tiny(swap_at_frac=None, snapshot_alphas=(1.0, 1.5, 2.0)), None, verbose=False)[2]
    updates = [h for h in mixed if h["type"] == "update"]
    assert set(updates[-1]["pool_alphas"]) <= {1.0, 1.5, 2.0}
    # Before the first snapshot is used the two runs see the same games.
    assert plain[1]["train_profit"] == mixed[1]["train_profit"]


def test_training_against_a_league_logs_its_share(tmp_path):
    # league_frac = 1 - heuristic_frac sends every policy group to the league, so the groups'
    # first games (which end within 4 updates, being staggered) are league games for certain.
    cfg = tiny(swap_at_frac=None, league_frac=0.7, total_steps=64 * 64 * 4)
    cfg = TrainConfig(**{**cfg.__dict__, "league": tuple(str(p) for p in _league(tmp_path, cfg))})
    state, final, history = ppo.train(cfg, None, verbose=False)
    updates = [h for h in history if h["type"] == "update"]
    assert all(len(u["league_games"]) == 3 for u in updates)
    assert sum(sum(u["league_games"]) for u in updates) > 0
    # The league is in play from the first update, before any snapshot.
    assert updates[0]["pool_size"] == 0 and abs(updates[0]["league_seat_frac"] - 0.7) < 0.1
    assert all(sum(u["pool_games"]) == 0 for u in updates)  # No group ever plays its own ring.
    assert all(bool(jnp.isfinite(x).all()) for x in jax.tree.leaves(state))
