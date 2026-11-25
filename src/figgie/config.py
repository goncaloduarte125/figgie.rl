"""Training configuration. Defaults are the spec's table, then CleanRL's where it is silent."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .entmax import ARMS, HeadConfig
from .rules import EnvConfig


@dataclass(frozen=True)
class TrainConfig:
    env: EnvConfig = EnvConfig()
    head: HeadConfig = ARMS["softmax"]
    entropy_coef: float = 0.01  # lambda, swept per arm over {0.003, 0.01, 0.03}.
    seed: int = 0
    total_steps: int = 50_000_000

    num_envs: int = 1024
    rollout: int = 128
    lr: float = 2.5e-4
    anneal_lr: bool = True
    clip: float = 0.2
    epochs: int = 4
    minibatches: int = 8
    gamma: float = 1.0
    gae_lambda: float = 0.95
    bptt: int = 32
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    reward_scale: float = 0.01  # Dollars to learning units; advantages are normalised anyway.

    pool_size: int = 16
    snapshot_every: int = 20
    snapshot_warmup: int = 50
    pfsp_q: float = 2.0
    pfsp_ema: float = 0.1
    heuristic_frac: float = 0.3
    opp_groups: int = 8  # Stagger groups; each plays one frozen snapshot at a time.

    swap_at_frac: float | None = None  # H5 runs only: opponents become MarketMaker-heavy at this fraction.
    swap_heuristic_frac: float = 0.9

    bc_games: int = 500
    bc_epochs: int = 10
    bc_batch: int = 1  # Episode by episode, as CS224R: 5,000 steps. At 32, BC learned only action frequencies.
    bc_lr: float = 1e-3
    bc_lift_weight: float = 15.0
    bc_margin: float = 0.0  # > 0: BC also pushes excluded actions this many logits below the support threshold.
    bc_margin_scope: str = "undemonstrated"  # Or "all": every excluded action (the first version; it erased lift and hit).

    eval_every: int = 2_500_000
    eval_games: int = 2048  # During training. SE about $1.1; the final eval uses 10,000.
    final_eval_games: int = 10_000

    # Phase 0 of the self-play study. Counted in pool snapshots, not updates: in self-play a
    # checkpoint is written at every N-th snapshot, so every saved checkpoint is also a pool
    # member and the lineage can be replayed. Best-response runs take no snapshots, so there it
    # means every N * snapshot_every updates. 0 = off; 1 = every snapshot.
    checkpoint_every: int = 0

    # Phase 2 of the self-play study. `league`: final.pkl paths of frozen opponents held outside the
    # snapshot ring; a group of opponent seats plays one with probability
    # league_frac / (1 - heuristic_frac), so league_frac is the share of all opponent seats.
    # `snapshot_alphas`: each snapshot is read out at an alpha drawn uniformly from this set.
    # Either one reads every pool member through the exact `mixed` head.
    league: tuple = ()
    league_frac: float = 0.35
    snapshot_alphas: tuple = ()

    @property
    def steps_per_update(self) -> int:
        return self.num_envs * self.rollout

    @property
    def num_updates(self) -> int:
        return self.total_steps // self.steps_per_update

    def to_dict(self) -> dict:
        d = asdict(self)
        d["env"] = self.env._asdict()
        d["head"] = self.head._asdict()
        return d
