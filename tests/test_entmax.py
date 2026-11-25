import jax
import jax.numpy as jnp
import numpy as np
import pytest

from figgie import entmax as M
from figgie.entmax import ARMS, HeadConfig

BISECT = HeadConfig("b", "bisect", 1.5, 1.5)
SIZES = [2, 7, 97, 1937]


def _random(key, n, scale=3.0, batch=64):
    k1, k2 = jax.random.split(key)
    theta = scale * jax.random.normal(k1, (batch, n))
    mask = jax.random.bernoulli(k2, 0.7, (batch, n)).at[:, 0].set(True)
    return theta, mask


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("arm,alpha", [("softmax", 1.0), ("entmax15", 1.5), ("sparsemax", 2.0)])
def test_is_distribution_with_exact_zero_on_illegal(arm, alpha, n):
    theta, mask = _random(jax.random.PRNGKey(n), n)
    p = M.policy_probs(ARMS[arm], theta, mask, alpha)
    assert np.allclose(p.sum(-1), 1.0, atol=1e-4)
    assert (p >= 0).all()
    assert (p[~mask] == 0).all()


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("scale", [0.1, 3.0, 30.0])
def test_closed_form_entmax15_matches_bisection(n, scale):
    theta, mask = _random(jax.random.PRNGKey(n + 1), n, scale)
    a = M.policy_probs(ARMS["entmax15"], theta, mask, 1.5)
    b = M.policy_probs(BISECT, theta, mask, jnp.asarray(1.5))
    assert np.abs(a - b).max() < 2e-3


@pytest.mark.parametrize("scale", [0.1, 3.0, 30.0])
def test_sparsemax_matches_bisection_at_alpha_2(scale):
    theta, mask = _random(jax.random.PRNGKey(3), 97, scale)
    a = M.policy_probs(ARMS["sparsemax"], theta, mask, 2.0)
    b = M.policy_probs(BISECT, theta, mask, jnp.asarray(2.0))
    assert np.abs(a - b).max() < 2e-3


def test_entmax15_kkt():
    """Stationarity: on the support, theta_a - p^(alpha-1)/(alpha-1) equals a constant tau."""
    theta, mask = _random(jax.random.PRNGKey(5), 97)
    p = np.asarray(M.policy_probs(ARMS["entmax15"], theta, mask, 1.5))
    theta = np.asarray(theta)
    for t, pi, m in zip(theta, p, np.asarray(mask)):
        on = pi > 1e-8
        tau = t[on] - np.sqrt(pi[on]) / 0.5
        assert tau.max() - tau.min() < 1e-2
        assert (t[m & ~on] <= tau.mean() + 1e-2).all()  # Dropped actions lie below tau.


def test_bisection_tends_to_softmax_as_alpha_tends_to_1():
    theta, mask = _random(jax.random.PRNGKey(6), 97)
    near = M.policy_probs(BISECT, theta, mask, jnp.asarray(1.01))
    soft = M.policy_probs(ARMS["softmax"], theta, mask, 1.0)
    assert np.abs(near - soft).max() < 0.02
    exact = M.policy_probs(BISECT, theta, mask, jnp.asarray(1.0))
    assert np.allclose(exact, soft, atol=1e-6)


def test_higher_alpha_is_sparser():
    theta, mask = _random(jax.random.PRNGKey(7), 257, 1.0)
    sizes = [
        float(M.support_size(BISECT, M.policy_probs(BISECT, theta, mask, jnp.asarray(a)), jnp.asarray(a)).mean())
        for a in (1.2, 1.5, 2.0)
    ]
    assert sizes[0] > sizes[1] > sizes[2]


@pytest.mark.parametrize("arm,alpha", [("softmax", 1.0), ("entmax15", 1.5), ("sparsemax", 2.0)])
def test_attached_jacobian_matches_finite_differences(arm, alpha):
    cfg = ARMS[arm]
    theta = jnp.array([1.0, 0.7, 0.2, -3.0, 0.4], jnp.float64 if jax.config.x64_enabled else jnp.float32)
    mask = jnp.array([True, True, True, True, False])
    jac = jax.jacobian(lambda t: M.base_probs(cfg, t, mask, alpha))(theta)
    eps = 1e-2
    for j in range(5):
        d = jnp.zeros(5).at[j].set(eps)
        fd = (M.base_probs(cfg, theta + d, mask, alpha) - M.base_probs(cfg, theta - d, mask, alpha)) / (2 * eps)
        assert np.abs(fd - jac[:, j]).max() < 2e-2, (j, fd, jac[:, j])


def test_tsallis_limits():
    p = jnp.array([0.5, 0.25, 0.25, 0.0])
    shannon = -(0.5 * np.log(0.5) + 0.5 * np.log(0.25))
    assert np.isclose(M.tsallis_entropy(p, 1.0), shannon)
    assert np.isclose(M.tsallis_entropy(p, 1.0005), shannon, atol=1e-3)
    assert np.isclose(M.tsallis_entropy(p, 1.002), shannon, atol=5e-3)  # Continuous across the switch (float32).
    assert np.isclose(M.tsallis_entropy(p, 2.0), (1 - (0.25 + 2 * 0.0625)) / 2)
    assert M.tsallis_entropy(jnp.array([1.0, 0.0]), 1.5) == 0


@pytest.mark.parametrize("alpha", [1.0, 1.5, 2.0, 1.0005])
def test_tsallis_gradient_is_finite_at_zero_probability(alpha):
    p = jnp.array([0.7, 0.3, 0.0])
    assert np.isfinite(jax.grad(lambda q: M.tsallis_entropy(q, alpha))(p)).all()


def test_fenchel_young_equals_cross_entropy_for_softmax():
    theta, mask = _random(jax.random.PRNGKey(8), 97, batch=32)
    target = jnp.argmax(jnp.where(mask, jax.random.normal(jax.random.PRNGKey(9), mask.shape), -jnp.inf), -1)
    fy = M.fenchel_young_loss(ARMS["softmax"], theta, mask, target, 1.0)
    ce = -jnp.take_along_axis(jax.nn.log_softmax(jnp.where(mask, theta, -jnp.inf)), target[..., None], -1)[..., 0]
    assert np.allclose(fy, ce, atol=1e-4)


@pytest.mark.parametrize("arm,alpha", [("entmax15", 1.5), ("sparsemax", 2.0)])
def test_fenchel_young_finite_nonnegative_and_learns_a_zero_probability_target(arm, alpha):
    cfg = ARMS[arm]
    theta = jnp.array([5.0, -5.0, 0.0])
    mask = jnp.ones(3, bool)
    target = jnp.asarray(1)
    assert M.base_probs(cfg, theta, mask, alpha)[1] == 0  # Cross-entropy would be undefined.
    loss = lambda t: M.fenchel_young_loss(cfg, t, mask, target, alpha)
    assert loss(theta) > 0
    grad = jax.grad(loss)(theta)
    assert grad[1] == -1.0  # The expert action still gets a gradient.
    # Zero exactly when the target is predicted with certainty.
    assert np.isclose(loss(jnp.array([-50.0, 50.0, -50.0])), 0.0, atol=1e-3)


def test_epsilon_mix_keeps_every_legal_action_reachable():
    theta = jnp.array([9.0, 0.0, -9.0, 1.0])
    mask = jnp.array([True, True, True, False])
    p = M.policy_probs(ARMS["entmax15_eps"], theta, mask, 1.5)
    assert (p[:3] >= 0.02 / 3 - 1e-7).all()
    assert p[3] == 0


def test_sampling_never_draws_exact_zeros():
    p = jnp.array([0.5, 0.0, 0.5, 0.0])
    draws = M.sample(jax.random.PRNGKey(0), jnp.tile(p, (5000, 1)))
    assert set(np.unique(draws).tolist()) == {0, 2}


def test_ratio_is_zero_not_nan_when_action_drops_out_of_support():
    cfg = ARMS["sparsemax"]
    mask = jnp.ones(3, bool)

    def ratio(theta):
        return M.policy_probs(cfg, theta, mask, 2.0)[1] / 0.3

    theta = jnp.array([5.0, -5.0, 0.0])
    assert ratio(theta) == 0
    assert np.isfinite(jax.grad(ratio)(theta)).all()


def test_softmax_top_keeps_the_smallest_set_with_95_percent_of_the_mass():
    cfg = ARMS["softmax_top"]
    theta, mask = _random(jax.random.PRNGKey(11), 257, batch=64)
    full = np.asarray(M.policy_probs(ARMS["softmax"], theta, mask, 1.0))
    p = np.asarray(M.policy_probs(cfg, theta, mask, 1.0))
    assert np.allclose(p.sum(-1), 1.0, atol=1e-4) and (p[~np.asarray(mask)] == 0).all()
    kept = p > 0
    mass = (full * kept).sum(-1)
    assert (mass >= 0.95 - 1e-5).all()
    # Minimal: dropping the smallest kept action falls below 95%.
    smallest = np.where(kept, full, np.inf).min(-1)
    assert (mass - smallest < 0.95 + 1e-5).all()
    # Kept actions keep their relative odds.
    row = np.flatnonzero(kept[0])
    assert np.allclose(p[0, row] / p[0, row].sum(), full[0, row] / full[0, row].sum(), atol=1e-5)
    assert (np.asarray(M.support_size(cfg, jnp.asarray(p), 1.0)) == kept.sum(-1)).all()


def test_softmax_top_jacobian_matches_finite_differences_with_the_set_fixed():
    cfg = ARMS["softmax_top"]
    theta = jnp.array([2.0, 1.5, 1.0, -4.0, -5.0, 0.0])
    mask = jnp.array([True, True, True, True, True, False])
    p = M.base_probs(cfg, theta, mask, 1.0)
    assert p[3] == 0 and p[4] == 0  # The tail is cut.
    jac = jax.jacobian(lambda t: M.base_probs(cfg, t, mask, 1.0))(theta)
    eps = 1e-3  # Small enough that the kept set does not change.
    for j in range(6):
        d = jnp.zeros(6).at[j].set(eps)
        fd = (M.base_probs(cfg, theta + d, mask, 1.0) - M.base_probs(cfg, theta - d, mask, 1.0)) / (2 * eps)
        assert np.abs(fd - jac[:, j]).max() < 2e-2, (j, fd, jac[:, j])


def test_softmax_top_bc_loss_is_plain_cross_entropy():
    theta, mask = _random(jax.random.PRNGKey(12), 97, batch=8)
    target = jnp.argmax(jnp.where(mask, theta, -jnp.inf), -1)
    a = M.fenchel_young_loss(ARMS["softmax_top"], theta, mask, target, 1.0)
    b = M.fenchel_young_loss(ARMS["softmax"], theta, mask, target, 1.0)
    assert np.allclose(a, b)


def test_temperature_sharpens_and_zero_is_argmax():
    """Evaluation temperature: softmax(theta / T), and T = 0 is the legal argmax."""
    theta = jax.random.normal(jax.random.PRNGKey(0), (5, 12))
    mask = jnp.ones((5, 12), bool).at[:, 3].set(False)
    theta = theta.at[:, 3].set(10.0)  # The best logit is illegal.
    cold = M.policy_probs(M.ARMS["softmax"]._replace(temperature=0.5), theta, mask, 1.0)
    np.testing.assert_allclose(cold, jax.nn.softmax(jnp.where(mask, 2.0 * theta, -jnp.inf)), atol=1e-6)
    for arm in ("softmax", "entmax15", "sparsemax"):
        hard = M.policy_probs(M.ARMS[arm]._replace(temperature=0.0), theta, mask, M.ARMS[arm].alpha_end)
        best = jnp.argmax(jnp.where(mask, theta, -jnp.inf), axis=-1)
        np.testing.assert_allclose(hard, jax.nn.one_hot(best, 12))
        sharp = M.policy_probs(M.ARMS[arm]._replace(temperature=0.5), theta, mask, M.ARMS[arm].alpha_end)
        base = M.policy_probs(M.ARMS[arm], theta, mask, M.ARMS[arm].alpha_end)
        assert (sharp.max(-1) >= base.max(-1) - 1e-6).all()


@pytest.mark.parametrize("arm,alpha", [("entmax15", 1.5), ("sparsemax", 2.0)])
def test_support_margin_penalty_pushes_only_excluded_actions_below_the_threshold(arm, alpha):
    cfg, margin = ARMS[arm], 1.0
    theta, mask = _random(jax.random.PRNGKey(3), 97, scale=1.0)
    target = jnp.zeros(theta.shape[0], jnp.int32)
    p0 = M.policy_probs(cfg, theta, mask, alpha)
    loss = lambda t: M.support_margin_penalty(cfg, t, mask, target, alpha, margin).sum()
    assert float(loss(theta)) > 0
    g = jax.grad(loss)(theta)
    # No gradient on the support, on illegal actions or on the target; never an upward push.
    assert float(jnp.abs(jnp.where((p0 > 0) | ~mask, g, 0.0)).max()) == 0.0
    assert float(jnp.abs(g[:, 0]).max()) == 0.0
    assert float(g.min()) >= 0.0
    for _ in range(300):
        theta = theta - 5.0 * jax.grad(loss)(theta)
    assert float(loss(theta)) < 1e-4
    p1 = M.policy_probs(cfg, theta, mask, alpha)
    np.testing.assert_allclose(p1, p0, atol=1e-5)  # The policy itself is unchanged.
    am1 = alpha - 1.0
    top = jnp.where(mask, theta, -jnp.inf).max(-1, keepdims=True)
    tau = top - p1.max(-1, keepdims=True) ** am1 / am1
    excluded = mask & (p1 == 0) & (jnp.arange(97) != 0)
    assert float(jnp.where(excluded, tau - theta, jnp.inf).min()) > margin - 0.02


def test_support_margin_penalty_is_zero_for_softmax():
    theta, mask = _random(jax.random.PRNGKey(4), 97)
    target = jnp.zeros(theta.shape[0], jnp.int32)
    assert float(M.support_margin_penalty(ARMS["softmax"], theta, mask, target, 1.0, 1.0).sum()) == 0.0
    assert float(M.support_margin_penalty(ARMS["anneal"], theta, mask, target, 1.0, 1.0).sum()) == 0.0


def test_support_margin_penalty_leaves_ineligible_actions_alone():
    cfg, alpha = ARMS["entmax15"], 1.5
    theta, mask = _random(jax.random.PRNGKey(5), 97, scale=1.0)
    target = jnp.zeros(theta.shape[0], jnp.int32)
    eligible = jnp.arange(97) >= 50  # Say the expert uses only the first 50 actions.
    g = jax.grad(lambda t: M.support_margin_penalty(cfg, t, mask, target, alpha, 1.0, eligible).sum())(theta)
    assert float(jnp.abs(g[:, :50]).max()) == 0.0
    assert float(g[:, 50:].max()) > 0.0


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("arm,alpha", [("softmax", 1.0), ("entmax15", 1.5), ("sparsemax", 2.0)])
def test_mixed_head_is_each_exact_head_at_its_alpha(arm, alpha, n):
    """Gate S2: the Phase 2 read-out acts exactly as the head each pool member was trained with."""
    theta, mask = _random(jax.random.PRNGKey(n + 1), n)
    want = M.policy_probs(ARMS[arm], theta, mask, alpha)
    got = M.policy_probs(M.MIXED, theta, mask, jnp.asarray(alpha))
    assert np.allclose(got, want, atol=1e-6)
    assert ((got > 0) == (want > 0)).all()  # Same support, not just close values.


def test_mixed_head_takes_a_different_alpha_per_member():
    """Members are vmapped with one alpha each, as in ppo.opponents_act."""
    theta, mask = _random(jax.random.PRNGKey(5), 97, batch=3)
    alphas = jnp.asarray([1.0, 1.5, 2.0])
    got = jax.vmap(lambda t, m, a: M.policy_probs(M.MIXED, t[None], m[None], a)[0])(theta, mask, alphas)
    for i, arm in enumerate(("softmax", "entmax15", "sparsemax")):
        assert np.allclose(got[i], M.policy_probs(ARMS[arm], theta[i : i + 1], mask[i : i + 1], float(alphas[i]))[0], atol=1e-6)
    assert M.mixed_alpha_ok(1.5) and not M.mixed_alpha_ok(1.3)
