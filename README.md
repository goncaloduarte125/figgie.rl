# Figgie: softmax vs sparse PPO

**Write-up:** [Learning what not to do: Sparsity in Figgie](https://goncaloduarte125.github.io/blog/2026/figgie-sparsity/)

Softmax gives every legal action some probability. Sparse heads (α-entmax) can assign exact zeros and rule
actions out. This repo asks whether that helps a PPO agent trade in Figgie, a four-player card market with
hidden information, as the action space grows from 97 to 1,937 actions. The only part of the agent that changes
is the head that turns logits into probabilities: **softmax**, **entmax-1.5** or **sparsemax**.

It is a pure-JAX implementation of the game, plus a zoo of heuristic bots, behaviour cloning, PPO with
prioritised fictitious self-play, and the evaluation tools used to compare the heads: cross-play,
exploitability lower bounds, and per-trade profit attribution.

## Results

**Sparsity helps on both fronts: the strongest trader (entmax-1.5) and the hardest to exploit (sparsemax) both
have sparse heads. Softmax is neither.**

- **Entmax-1.5 is the strongest trader.** It beats softmax against fixed bots at every market size and in both
  matchups, by $5–7/game on the mixed bot table:

  | Market | Actions | Softmax | Entmax-1.5 |
  | --- | --- | --- | --- |
  | 10 prices | 97 | $7.3 | **$12.8** |
  | 30 prices | 257 | $10.2 | **$17.3** |
  | 120 prices | 977 | $13.4 | **$20.2** |
  | 30 prices + 1,680 decoys | 1,937 | $10.0 | **$16.7** |

  *Median profit per game over five seeds against one FairValue, one Bayesian and one MarketMaker bot.*

- **It is not just a colder softmax.** Cooling softmax to its best tuned temperature (T = 0.35) still leaves
  entmax ahead by $4.4/game on the mixed table, with all 35 paired comparisons in entmax's favour. At the same
  table, entmax beats cooled softmax by $12.3/game, and leads in 25 of 25 seed pairs.
- **The policies really are sparse.** At 30 prices, entmax keeps about 33 of 167 legal actions in support and
  puts 25% on its favourite action. Softmax spreads over all 157 and peaks at 7%.
- **Decoys exposed a failure mode, and a fix.** Once a sparse head gives a useless action zero probability, the
  imitation loss stops pushing on it, and later updates can revive it. A margin on undemonstrated actions
  (`--bc-margin`) cuts money burned on decoys from $9.5–13.6 to $0.0–0.3 per game. With the fix, entmax beats
  cooled softmax in 45 of 45 padded comparisons, up from 23.
- **Sparsemax is the hardest to exploit.** A trained attacker earns less against sparsemax than against softmax
  in every tested market. Training against a shared league of all three heads cuts its best attacker to
  **$4.1/game**, versus $16.3 for softmax and $17.5 for entmax-1.5.
- **Entmax-1.5's exploitability persists.** It is the most exploitable head at every size, and doubling
  training to 100M steps does not close the gap.

The exponent α moves a policy between these two ends: ruling actions out lets entmax concentrate on profitable
trades, while stronger sparsity plus league training leaves opponents fewer stray quotes to exploit.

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