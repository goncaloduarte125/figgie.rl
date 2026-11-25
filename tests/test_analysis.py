import jax
import jax.numpy as jnp
import numpy as np

from figgie import bots, grid, match as M, metrics, stats
from figgie import rules as R
from figgie.entmax import ARMS
from figgie.networks import Actor, zero_hidden
from figgie.rules import EnvConfig


def test_run_counts_match_the_spec():
    main = grid.main_grid()
    sweep = grid.lambda_sweep()
    assert len(main) == 135
    assert len(sweep) == 30
    assert len(main) + len(sweep) == 165
    assert len({r.name for r in main + sweep}) == 165
    assert not set(grid.MAIN_SEEDS) & set(grid.SWEEP_SEEDS)
    assert len([r for r in main if r.arm in grid.HEAD_ARMS]) == 105
    assert {r.env for r in main if r.arm in grid.FIX_ARMS} == set(R.FIX_ARM_SIZES)


def test_only_h5_runs_are_separate_and_cover_every_arm():
    h5 = grid.h5_runs()
    assert len(h5) == 75
    assert {r.arm for r in h5} == set(grid.ALL_ARMS)
    assert {r.env for r in h5} == set(R.FIX_ARM_SIZES)
    assert not {r.name for r in h5} & {r.name for r in grid.main_grid() + grid.lambda_sweep()}


def test_bootstrap_interval():
    iv = stats.bootstrap_median([1.0, 2.0, 3.0, 4.0, 100.0])
    assert iv.median == 3.0 and iv.low <= 3.0 <= iv.high
    assert iv.excludes(1000.0) and not iv.excludes(3.0)
    assert stats.bootstrap_median([]).n == 0


def test_steps_to_reach():
    assert stats.steps_to_reach([1, 2, 3, 4], [0, 0, 9, 9], 5, smooth=1) == 3
    assert stats.steps_to_reach([1, 2, 3], [0, 0, 0], 5) is None


def test_bootstrap_slope_detects_trend_and_flatness():
    x = [1.0, 1.5, 2.0]
    up = stats.bootstrap_slope(x, [[1, 1.1, 0.9], [2, 2.1, 1.9], [3, 3.1, 2.9]])
    assert up.low > 0
    flat = stats.bootstrap_slope(x, [[1, 2, 3], [3, 1, 2], [2, 3, 1]])
    assert flat.low <= 0 <= flat.high


def _fv(hand, known, others, posterior, n=4000):
    return np.asarray(
        metrics.sample_fair_values(
            jax.random.PRNGKey(0), jnp.array(hand), jnp.array(known), jnp.array(others), jnp.array(posterior, jnp.float32), n
        )
    )


def test_fair_value_with_a_certain_deck_and_settled_majority():
    # Deck 1: goal clubs with 10 cards, bonus 100. I hold 6 clubs, so a 7th pays only $10.
    post = np.zeros(12)
    post[1] = 1.0
    hand = [0, 6, 2, 2]
    known = np.zeros((3, 4), int)
    fv = _fv(hand, known, [10, 10, 10], post)
    assert np.isclose(fv[1], 10.0, atol=1e-5)
    assert np.allclose(fv[[0, 2, 3]], 0.0)  # Other suits pay nothing.


def test_fair_value_when_the_next_card_breaks_a_known_tie():
    # Deck 1 again. All remaining clubs are public: I hold 3, others hold 3, 3, 1 (10 in all).
    # Now I tie two others and get a third of 100. A fourth club wins all of it.
    post = np.zeros(12)
    post[1] = 1.0
    known = np.array([[0, 3, 0, 0], [0, 3, 0, 0], [0, 1, 0, 0]])
    fv = _fv([0, 3, 0, 0], known, [10, 10, 10], post, 500)
    assert np.isclose(fv[1], 10 + 100 - 100 / 3, atol=1e-3)


def test_fair_value_mixes_over_the_posterior():
    # Half deck 1 (goal clubs), half deck 3 (goal spades). A settled 6 of each pays $5.
    post = np.zeros(12)
    post[[1, 3]] = 0.5
    fv = _fv([6, 6, 0, 0], np.zeros((3, 4), int), [10, 10, 10], post, 6000)
    assert abs(fv[0] - 5) < 0.6 and abs(fv[1] - 5) < 0.6


def test_probe_catches_leaky_bot_but_not_a_silent_one():
    """The Phase 5 control, at a size small enough for CI."""
    env = EnvConfig(30)
    k = jax.random.split(jax.random.PRNGKey(0), 4)
    leaky = metrics.collect_quote_history(env, (bots.LEAKY, *M.FIXED_POOL), k[0], 4096)
    leak = metrics.leakage(leaky, k[1])
    silent = metrics.collect_quote_history(env, (bots.NOOP, *M.FIXED_POOL), k[2], 4096)
    none = metrics.leakage(silent, k[3])
    assert leak["quote"]["hand_acc"] > 0.8, leak
    assert leak["hand_leak"] > none["hand_leak"] + 0.2, (leak, none)


def test_value_band_and_behaviour_run_on_each_head():
    env = EnvConfig(10)
    params = Actor(env.num_actions).init(jax.random.PRNGKey(0), zero_hidden(1), jnp.zeros((1, R.OBS_DIM)))
    for arm, alpha in (("softmax", 1.0), ("sparsemax", 2.0), ("entmax15", 1.5)):
        band = metrics.value_band(env, ARMS[arm], params, alpha, jax.random.PRNGKey(1), n_games=16, n_deals=50)
        assert 0 <= band["coverage"] <= 1
        assert len(band["width_by_tick"]) == 10
        beh = metrics.behaviour(env, ARMS[arm], params, alpha, jax.random.PRNGKey(2), n_games=32)
        assert beh["quotes_per_game"] >= 0 and beh["support_eval"] >= 1


def test_band_for_side_support_vs_mass():
    env = EnvConfig(10)
    p = jnp.zeros((1, 4, 10)).at[0, 0, 2].set(0.25).at[0, 0, 4].set(0.25)
    lo, hi = metrics._band_for_side(env, p, is_softmax=False)
    assert lo[0, 0] == 9 and hi[0, 0] == 15
    assert np.isnan(lo[0, 1])
    q = jnp.zeros((1, 4, 10)).at[0, 0].set(0.1)
    lo, hi = metrics._band_for_side(env, q, is_softmax=True)
    assert lo[0, 0] == 3 and hi[0, 0] == 30


def test_quote_history_is_aligned_with_targets():
    env = EnvConfig(30)
    d = metrics.collect_quote_history(env, (bots.LEAKY, *M.FIXED_POOL), jax.random.PRNGKey(0), 256)
    assert d["x"].shape == (256, 60, 16)
    assert d["public"].shape == (256, 60, 12)
    assert (d["init_hand"].sum(axis=1) == 10).all()
    assert set(np.unique(d["goal"]).tolist()) <= {0, 1, 2, 3}


def test_sp0_mirrors_the_main_grid_p30_cells():
    """Phase 0 re-runs one main-grid cell per head arm, so their finals must be comparable."""
    sp0 = grid.sp0_runs()
    main = grid.main_grid()
    assert len(sp0) == 15 and {r.arm for r in sp0} == set(grid.HEAD_ARMS)
    assert {r.env for r in sp0} == {EnvConfig(30)}
    assert all(r.stage == "sp0" and r.name.startswith("sp0/") for r in sp0)
    assert not {r.name for r in sp0} & {r.name for r in main + grid.h5_runs() + grid.lambda_sweep()}
    cell = lambda r: (r.arm, r.env, r.seed, r.lam)
    assert {cell(r) for r in sp0} == {
        cell(r) for r in main if r.arm in grid.HEAD_ARMS and r.env == EnvConfig(30)
    }
    # The lambda choice has to follow the main grid's, or the cells are not comparable.
    best = {"entmax15": 0.003, "sparsemax": 0.03}
    assert {cell(r) for r in grid.sp0_runs(best)} == {
        cell(r) for r in grid.main_grid(best) if r.arm in grid.HEAD_ARMS and r.env == EnvConfig(30)
    }


def test_trunc_runs_cover_every_size_and_leave_the_spec_grid_alone():
    runs = grid.trunc_runs()
    assert len(runs) == 35 and {r.arm for r in runs} == {"softmax_top"}
    assert {r.env for r in runs} == set(R.ALL_SIZES)
    assert all(r.name.startswith("main/") for r in runs)
    assert not {r.name for r in runs} & {r.name for r in grid.main_grid() + grid.h5_runs() + grid.lambda_sweep()}


def test_sp1_is_ninety_best_responses_on_saved_checkpoints():
    jobs = grid.sp1_jobs()
    assert len(jobs) == 90 and len(set((r.name, p, a) for r, p, a in jobs)) == 90
    assert {r.name for r, _, _ in jobs} <= {r.name for r in grid.sp0_runs()}
    # Every checkpoint point has to be one sp0 saves: warmup 50, then every 20 updates.
    assert all(p == "final" or (int(p[3:]) - 50) % 20 == 0 for _, p, _ in jobs)


def test_cyclic_triples_ignores_undecided_pairs():
    se = np.full((3, 3), 0.5)
    rock = np.array([[0.0, 3, -3], [-3, 0, 3], [3, -3, 0]])  # 0 beats 1, 1 beats 2, 2 beats 0.
    assert stats.cyclic_triples(rock, se) == {
        "triples": 1, "decided_triples": 1, "cyclic_triples": 1, "pairs": 3, "decided_pairs": 3}
    ladder = np.array([[0.0, 3, 3], [-3, 0, 3], [-3, -3, 0]])
    assert stats.cyclic_triples(ladder, se)["cyclic_triples"] == 0
    noisy = rock.copy()
    noisy[0, 1], noisy[1, 0] = 0.4, -0.4  # Inside 2 SE: the loop is no longer evidence.
    out = stats.cyclic_triples(noisy, se)
    assert out["decided_triples"] == 0 and out["decided_pairs"] == 2


def test_splong_is_sp0_at_twice_the_budget():
    long, sp0 = grid.splong_runs(), grid.sp0_runs()
    assert len(long) == 15 and all(r.stage == "splong" for r in long)
    assert [(r.arm, r.env, r.seed, r.lam) for r in long] == [(r.arm, r.env, r.seed, r.lam) for r in sp0]
    updates = grid.SPLONG_STEPS // (1024 * 128)
    # Every BR point but the final is a checkpoint the run saves: warmup 50, then every 20 updates.
    assert all(p == "final" or (int(p[3:]) - 50) % 20 == 0 and int(p[3:]) <= updates for p in grid.SPLONG_POINTS)
    assert len(grid.splongbr_jobs()) == 54
