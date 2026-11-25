"""The map from logits to probabilities: softmax, 1.5-entmax, sparsemax, general alpha.

With the Tsallis regulariser S_alpha below, the maximiser of <theta, p> + S_alpha(p) is
    p_a = [(alpha - 1) (theta_a - tau)]_+ ^ (1 / (alpha - 1)),
with tau set so that p sums to 1. Solving for p is not differentiated through. The exact
Jacobian, J = diag(w) - w w^T / sum(w) with w_a = p_a^(2 - alpha) on the support, is
attached by `_attach_jacobian`. Illegal actions are exact zeros in every mode.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

SOFTMAX_SUPPORT_THRESHOLD = 1e-3
_SHANNON_BELOW = 1.001
_BISECT_ITERS = 30


class HeadConfig(NamedTuple):
    """One arm's head. `mode` picks the solver; alpha runs alpha_start -> alpha_end."""

    name: str = "softmax"
    mode: str = "softmax"  # softmax | entmax15 | sparsemax | bisect | mixed
    alpha_start: float = 1.0
    alpha_end: float = 1.0
    epsilon: float = 0.0
    top_p: float = 0.0  # > 0: keep the smallest set of actions holding this much mass.
    temperature: float = 1.0  # Evaluation only: logits are divided by this; 0 means argmax.

    def alpha_at(self, frac: float) -> float:
        return self.alpha_start + (self.alpha_end - self.alpha_start) * min(max(frac, 0.0), 1.0)


ARMS = {
    "softmax": HeadConfig("softmax", "softmax", 1.0, 1.0),
    "entmax15": HeadConfig("entmax15", "entmax15", 1.5, 1.5),
    "sparsemax": HeadConfig("sparsemax", "sparsemax", 2.0, 2.0),
    "anneal": HeadConfig("anneal", "bisect", 1.0, 2.0),
    "entmax15_eps": HeadConfig("entmax15_eps", "entmax15", 1.5, 1.5, 0.02),
    # Softmax whose behaviour policy drops the tail outside the top 95% of mass. Separates
    # "sparse heads learn better" from "softmax pays for sampling its tail".
    "softmax_top": HeadConfig("softmax_top", "softmax", 1.0, 1.0, 0.0, 0.95),
}


# Opponent read-out for the self-play study Phase 2: one static head for a pool whose members were
# trained with different heads. It picks the exact solver by each member's alpha, so it is only
# defined at these alphas; `mixed_alpha_ok` is the check for pool loaders.
MIXED = HeadConfig("mixed", "mixed", 1.0, 1.0)
MIXED_ALPHAS = (1.0, 1.5, 2.0)
PLAIN_MODES = {"softmax": 1.0, "entmax15": 1.5, "sparsemax": 2.0}


def mixed_alpha_ok(alpha) -> bool:
    return any(abs(float(alpha) - a) < 1e-6 for a in MIXED_ALPHAS)


def tsallis_entropy(p: jnp.ndarray, alpha) -> jnp.ndarray:
    """S_alpha(p) = (1 - sum p^alpha) / (alpha (alpha - 1)); Shannon at alpha = 1."""
    safe_alpha = jnp.where(alpha < _SHANNON_BELOW, 1.5, alpha)
    safe_p = jnp.where(p > 0, p, 1.0)
    power = jnp.where(p > 0, safe_p**safe_alpha, 0.0).sum(axis=-1)
    tsallis = (1.0 - power) / (safe_alpha * (safe_alpha - 1.0))
    shannon = -(jnp.where(p > 0, p * jnp.log(safe_p), 0.0)).sum(axis=-1)
    return jnp.where(alpha < _SHANNON_BELOW, shannon, tsallis)


def _sorted_desc(theta, mask):
    """Legal logits sorted descending, with illegal entries pushed to the end as 0."""
    sorted_all = -jnp.sort(jnp.where(mask, -theta, jnp.inf), axis=-1)
    legal = jnp.isfinite(sorted_all)
    return jnp.where(legal, sorted_all, 0.0), legal


def _center(theta, mask):
    top = jnp.where(mask, theta, -jnp.inf).max(axis=-1, keepdims=True)
    return jnp.where(mask, theta - top, 0.0)


def _sparsemax_solve(theta, mask):
    s, legal = _sorted_desc(theta, mask)
    k = jnp.arange(1, theta.shape[-1] + 1, dtype=theta.dtype)
    tau_k = (jnp.cumsum(s, axis=-1) - 1.0) / k
    support = ((s > tau_k) & legal).sum(axis=-1, keepdims=True)
    tau = jnp.take_along_axis(tau_k, jnp.maximum(support, 1) - 1, axis=-1)
    return jnp.where(mask, jnp.maximum(theta - tau, 0.0), 0.0)


def _entmax15_solve(theta, mask):
    s, legal = _sorted_desc(theta, mask)
    k = jnp.arange(1, theta.shape[-1] + 1, dtype=theta.dtype)
    s1, s2 = jnp.cumsum(s, axis=-1), jnp.cumsum(s * s, axis=-1)
    disc = s1 * s1 - k * (s2 - 4.0)  # sum_{i<=k} (s_i - tau)^2 = 4
    tau_k = (s1 - jnp.sqrt(jnp.maximum(disc, 0.0))) / k
    next_s = jnp.concatenate([s[..., 1:], jnp.zeros_like(s[..., :1])], axis=-1)
    next_legal = jnp.concatenate([legal[..., 1:], jnp.zeros_like(legal[..., :1])], axis=-1)
    consistent = (disc >= 0) & legal & (s > tau_k) & (~next_legal | (next_s <= tau_k))
    first = jnp.argmax(consistent, axis=-1, keepdims=True)  # Smallest consistent support.
    fallback = jnp.maximum(legal.sum(axis=-1, keepdims=True) - 1, 0)
    first = jnp.where(consistent.any(axis=-1, keepdims=True), first, fallback)
    tau = jnp.take_along_axis(tau_k, first, axis=-1)
    return jnp.where(mask, (jnp.maximum(theta - tau, 0.0) / 2.0) ** 2, 0.0)


def _bisect_solve(theta, mask, alpha):
    """Any alpha > 1, by bisection on tau. Works in log space so alpha near 1 is stable."""
    am1 = alpha - 1.0
    n = mask.sum(axis=-1, keepdims=True).astype(theta.dtype)
    top = jnp.where(mask, theta, -jnp.inf).max(axis=-1, keepdims=True)

    def probs(tau):
        x = am1 * (theta - tau)
        active = mask & (x > 0)
        safe = jnp.where(active, x, 1.0)
        return jnp.where(active, jnp.exp(jnp.log(safe) / am1), 0.0)

    lo = top - 1.0 / am1  # Top action alone would have p = 1, so the sum is >= 1.
    hi = top - n ** (-am1) / am1  # Top action has p = 1/n, so the sum is <= 1.

    def body(bounds, _):
        lo, hi = bounds
        mid = 0.5 * (lo + hi)
        too_much = probs(mid).sum(axis=-1, keepdims=True) > 1.0
        return (jnp.where(too_much, mid, lo), jnp.where(too_much, hi, mid)), None

    (lo, hi), _ = jax.lax.scan(body, (lo, hi), None, length=_BISECT_ITERS)
    return probs(0.5 * (lo + hi))


def _softmax(theta, mask):
    return jax.nn.softmax(jnp.where(mask, theta, -jnp.inf), axis=-1)


def _attach_jacobian(p, theta, alpha):
    """Value p, Jacobian diag(w) - w w^T / sum(w). This gives softmax's Jacobian at alpha = 1."""
    p = jax.lax.stop_gradient(p)
    safe = jnp.where(p > 0, p, 1.0)
    w = jnp.where(p > 0, safe ** (2.0 - alpha), 0.0)
    dtheta = theta - jax.lax.stop_gradient(theta)
    mean = (w * dtheta).sum(axis=-1, keepdims=True) / w.sum(axis=-1, keepdims=True)
    return p + w * (dtheta - mean)


def _solve(cfg: HeadConfig, theta, mask, alpha):
    theta = jax.lax.stop_gradient(theta)
    if cfg.mode == "softmax":
        return _softmax(theta, mask)
    centered = _center(theta, mask)
    if cfg.mode == "sparsemax":
        p = _sparsemax_solve(centered, mask)
    elif cfg.mode == "entmax15":
        p = _entmax15_solve(centered, mask)
    elif cfg.mode == "mixed":
        # Every branch is computed and one is selected: alpha is traced (one per pool member).
        p = jnp.where(
            alpha < _SHANNON_BELOW,
            _softmax(theta, mask),
            jnp.where(alpha < 1.75, _entmax15_solve(centered, mask), _sparsemax_solve(centered, mask)),
        )
    elif cfg.mode == "bisect":
        safe_alpha = jnp.maximum(alpha, _SHANNON_BELOW)
        p = jnp.where(
            alpha < _SHANNON_BELOW,
            _softmax(theta, mask),
            _bisect_solve(centered, mask, safe_alpha),
        )
    else:
        raise ValueError(f"unknown head mode {cfg.mode}")
    return p / p.sum(axis=-1, keepdims=True)


def _top_p(p, top_p):
    """Keep the smallest set of actions holding top_p of the mass, renormalised.

    On the kept set S this is softmax over theta_S, so the attached Jacobian (w = p on S)
    is exact with S held fixed; actions outside S get no gradient, as with entmax.
    """
    desc = -jnp.sort(-p, axis=-1)
    kept = (jnp.cumsum(desc, axis=-1) - desc) < top_p
    cutoff = jnp.min(jnp.where(kept, desc, jnp.inf), axis=-1, keepdims=True)
    p = jnp.where(p >= cutoff, p, 0.0)
    return p / p.sum(axis=-1, keepdims=True)


def base_probs(cfg: HeadConfig, logits, mask, alpha):
    """alpha-entmax over legal actions, without the epsilon mix.

    The top-p cut applies here, not in `_solve`, so BC's Fenchel-Young loss stays plain
    cross-entropy for softmax_top and its warm start matches the softmax arm.
    """
    p = _solve(cfg, logits, mask, alpha)
    if cfg.top_p > 0:
        p = _top_p(p, cfg.top_p)
    return _attach_jacobian(p, logits, alpha)


def policy_probs(cfg: HeadConfig, logits, mask, alpha):
    """The behaviour policy: (1 - eps) entmax + eps uniform-over-legal."""
    if cfg.temperature == 0.0:
        best = jnp.argmax(jnp.where(mask, logits, -jnp.inf), axis=-1)
        return jax.nn.one_hot(best, logits.shape[-1], dtype=logits.dtype)
    if cfg.temperature != 1.0:
        logits = logits / cfg.temperature
    p = base_probs(cfg, logits, mask, alpha)
    if cfg.epsilon > 0:
        uniform = mask / mask.sum(axis=-1, keepdims=True)
        p = (1.0 - cfg.epsilon) * p + cfg.epsilon * uniform
    return p


def support_size(cfg: HeadConfig, p, alpha):
    """Actions with nonzero probability; untruncated softmax counts probability above 1e-3."""
    if cfg.top_p > 0:
        return (p > 0).sum(axis=-1)
    threshold = jnp.where(jnp.asarray(alpha) < _SHANNON_BELOW, SOFTMAX_SUPPORT_THRESHOLD, 0.0)
    return (p > threshold).sum(axis=-1)


def fenchel_young_loss(cfg: HeadConfig, logits, mask, target, alpha):
    """L(theta, y) = <theta, p*> + S_alpha(p*) - theta_y. Cross-entropy at alpha = 1.

    Defined even when the target has zero probability, and uses the base map without
    the epsilon mix. p* is a constant by Danskin's theorem, so the gradient is p* - e_y.
    """
    p = jax.lax.stop_gradient(_solve(cfg, logits, mask, alpha))
    theta = jnp.where(mask, logits, 0.0)
    theta_y = jnp.take_along_axis(theta, target[..., None], axis=-1)[..., 0]
    return (theta * p).sum(axis=-1) + tsallis_entropy(p, alpha) - theta_y


def support_margin_penalty(cfg: HeadConfig, logits, mask, target, alpha, margin, eligible=None):
    """Hinge that keeps excluded actions at least `margin` logits below the threshold tau.

    A sparse head gives an excluded action no gradient, so BC leaves it wherever it happened to
    stop: just under tau. Any later fall in tau then lets whole blocks of such actions back in.
    This is the mean over excluded legal actions (never the target) of [theta_a - (tau - margin)]_+,
    with tau held constant, so it only pushes excluded logits down. Zero for softmax, which has
    no threshold and already pushes every unlikely action down. `eligible` ([A] bool) restricts
    the hinge to some actions; BC passes the actions the expert never takes, because pushing
    down demonstrated actions (lift, hit) wherever they are not the target erases them.
    """
    if cfg.mode == "softmax":
        return jnp.zeros(logits.shape[:-1], logits.dtype)
    p = jax.lax.stop_gradient(_solve(cfg, logits, mask, alpha))
    am1 = jnp.maximum(alpha, _SHANNON_BELOW) - 1.0
    top = jax.lax.stop_gradient(jnp.where(mask, logits, -jnp.inf).max(axis=-1, keepdims=True))
    # On the support, p = [(alpha - 1)(theta - tau)]^(1 / (alpha - 1)); read tau off the top action.
    tau = top - p.max(axis=-1, keepdims=True) ** am1 / am1
    is_target = jnp.arange(logits.shape[-1]) == target[..., None]
    excluded = mask & (p == 0) & ~is_target
    if eligible is not None:
        excluded = excluded & eligible
    violation = jnp.where(excluded, jnp.maximum(logits - (tau - margin), 0.0), 0.0)
    penalty = violation.sum(axis=-1) / jnp.maximum(excluded.sum(axis=-1), 1)
    return jnp.where(alpha < _SHANNON_BELOW, 0.0, penalty)  # The anneal arm starts as softmax.


def sample(key, p):
    """Sample from p; exact zeros are never drawn."""
    safe = jnp.where(p > 0, p, 1.0)
    return jax.random.categorical(key, jnp.where(p > 0, jnp.log(safe), -jnp.inf), axis=-1)
