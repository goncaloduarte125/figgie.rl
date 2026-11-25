#!/usr/bin/env python
"""Is softmax behind because it learns slower, or because sampling its long tail costs chips?

Re-evaluates the finished softmax checkpoints of the main grid against the fixed pool with
the tail removed, then compares with the entmax-1.5 and sparsemax returns in final.json.
If truncated softmax closes most of the gap, the sparse heads' edge is an evaluation effect
rather than faster learning.

Modes (all sampled, never argmax):
  full     the policy as trained (should match final.json up to noise)
  thr1e-3  drop actions with probability <= 1e-3, the threshold used for softmax support
  top0.95  keep the smallest set of actions holding 95% of the mass

Every mode uses the same keys, so the comparison between modes is paired.

    python scripts/truncated_eval.py --games 10000
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from figgie import entmax, match as M, stats
from figgie import rules as R
from figgie.entmax import HeadConfig
from figgie.ppo import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
MODES = ("full", "thr1e-3", "top0.95")
SPARSE = {"entmax15": "lam0.01", "sparsemax": "lam0.003"}
_base_policy_probs = entmax.policy_probs
_mode = "full"


def _renorm(p, keep):
    p = jnp.where(keep, p, 0.0)
    return p / p.sum(axis=-1, keepdims=True)


def _truncated_policy_probs(cfg, logits, mask, alpha):
    p = _base_policy_probs(cfg, logits, mask, alpha)
    if _mode == "thr1e-3":
        # The argmax action always survives, so the row never becomes all zeros.
        return _renorm(p, (p > 1e-3) | (p == p.max(axis=-1, keepdims=True)))
    if _mode == "top0.95":
        desc = -jnp.sort(-p, axis=-1)
        mass_before = jnp.cumsum(desc, axis=-1) - desc
        kept = mass_before < 0.95
        cutoff = jnp.min(jnp.where(kept, desc, jnp.inf), axis=-1, keepdims=True)
        return _renorm(p, p >= cutoff)
    return p


# match.py looks this up at trace time, so the patch reaches its jitted runner.
entmax.policy_probs = _truncated_policy_probs


def set_mode(mode):
    global _mode
    _mode = mode
    M._RUNNERS.clear()  # Runners are cached per seat layout and would keep the old mode.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--games", type=int, default=10_000)
    ap.add_argument("--sizes", nargs="*", default=None, help="Size names such as P30_K0; default all 7.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    runs_dir = Path(args.runs_dir)
    out = Path(args.out) if args.out else runs_dir / "report" / "truncation.json"
    sizes = [e for e in R.ALL_SIZES if args.sizes is None or e.name in args.sizes]

    result = {}
    for env in sizes:
        seed_dirs = sorted((runs_dir / "main" / env.name / "softmax" / "lam0.01").glob("seed*"))
        per_mode = {m: [] for m in MODES}
        for d in seed_dirs:
            ck = load_checkpoint(d / "final.pkl")
            head = HeadConfig(**ck["config"]["head"])
            key = jax.random.PRNGKey(1_000 + int(d.name[4:]))
            for mode in MODES:
                set_mode(mode)
                s = M.evaluate_policy(env, head, ck["params"], ck["alpha"], key, args.games, M.FIXED_POOL)
                per_mode[mode].append(s["profit"])
                print(f"{env.name:10s} {d.name} {mode:8s} {s['profit']:+6.2f} ± {s['profit_se']:.2f}", flush=True)

        entry = {"softmax": {}}
        for mode, vals in per_mode.items():
            entry["softmax"][mode] = {"per_seed": vals, **stats.bootstrap_median(vals).__dict__}
        for mode in MODES[1:]:
            gain = [t - f for t, f in zip(per_mode[mode], per_mode["full"])]
            entry["softmax"][f"{mode}_minus_full"] = stats.bootstrap_median(gain).__dict__
        for arm, lam in SPARSE.items():
            finals = [json.loads(f.read_text())["pool"]["profit"]
                      for f in sorted((runs_dir / "main" / env.name / arm / lam).glob("seed*/final.json"))]
            entry[arm] = stats.bootstrap_median(finals).__dict__
            for mode in MODES:
                ref = float(np.median(per_mode[mode]))
                entry[arm][f"gap_vs_{mode}"] = stats.bootstrap_median([v - ref for v in finals]).__dict__
        result[env.name] = entry

        line = " ".join(f"{m} {entry['softmax'][m]['median']:+.1f}" for m in MODES)
        gaps = " ".join(f"{arm} gap {entry[arm]['gap_vs_full']['median']:+.1f} -> {entry[arm]['gap_vs_thr1e-3']['median']:+.1f}"
                        for arm in SPARSE)
        print(f"== {env.name}: softmax {line} | {gaps}", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
