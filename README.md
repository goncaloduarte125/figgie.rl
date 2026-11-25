# Figgie: softmax vs sparse PPO

A pure-JAX implementation of the card-trading game Figgie, plus a PPO agent whose only varying part is the
head that turns logits into probabilities: softmax, entmax-1.5 or sparsemax (alpha-entmax). The repo includes
the environment, a zoo of heuristic bots, behaviour cloning, PPO training, and the evaluation tools used to
compare the heads: cross-play, exploitability lower bounds, and per-trade profit attribution.

## Layout

| Path | What it holds |
| --- | --- |
| `src/figgie/rules.py`, `env.py`, `bots.py` | Rules, vectorised env, heuristic bots |
| `src/figgie/entmax.py`, `networks.py`, `ppo.py`, `bc.py` | Heads, networks, training |
| `src/figgie/match.py`, `metrics.py`, `stats.py`, `grid.py` | Evaluation, metrics, statistics, run list |
| `src/figgie/attribution.py` | Per-trade profit attribution (an exact identity) |
| `scripts/` | One entry point per experiment phase |
| `tests/` | Unit tests |

## Install

```bash
pip install -e ".[dev]"
pytest
```

The default dependency is `jax[cuda12]`. On a machine without a GPU, install plain `jax` first.

## Running

Nothing in this repo picks a GPU. Every script runs on the first GPU visible to the process that launches it.
`scripts/run_grid.py` takes `--shard i/n`, so one process per GPU can split a grid. Every script skips work
that has already finished and writes to `runs/`.

| Task | Command |
| --- | --- |
| One training run | `scripts/train.py` |
| A stage of the run grid | `scripts/run_grid.py --stage <stage>` |
| Env throughput | `scripts/profile_env.py` |
| Bot tournament | `scripts/gate1_tournament.py` |
| Temperature control | `scripts/temperature_eval.py` |
| Head to head | `scripts/crossplay.py --a <arm> --temp-b 0.35`; `--tables 4` for four copies |
| Exploitability | `scripts/run_grid.py --stage br` and `--stage br2`, then `scripts/exploitability.py` |
| Profit attribution | `scripts/attribution.py --a <arm>` |
| Decoy mechanism | `scripts/decoy_mechanism.py --arm entmax15 --seed 1` |

Run any script with `--help` to see its options.

## Implementation choices

- **69-dim observation.** Hand 4, cash 4, quotes 32, tick 1, lift feature 4, posterior 12, and the public
  card counts of the three opponents 12.
- **Lift-opportunity feature.** `max(0, eb(s) - best ask) / 30`.
- **Crossing quotes.** Illegal; every trade goes through lift or hit.
- **Price ties.** Go to the earlier seat in the game's resolution order.
- **Decoys.** Padding actions that each burn $1, paid to nobody.
- **Heuristic share.** 30% of opponent seats.
- **Posterior.** Ozerov's closed form over known cards, using lower-bound counts.
- **Goal suit.** Derived from the deck table.
- **Scales.** Rewards × 0.01 with normalised advantages; encoder size 256.
- **BC batch.** One game per gradient step, 5,000 steps. At 32 games per step, BC learned only action
  frequencies.
- **Margin BC** (`train.py --bc-margin 1.0`). A hinge pushes each action the expert never takes at least
  1.0 logit below the sparse head's support threshold. This stops the sparse heads from putting
  probability on dominated actions.
