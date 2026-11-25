"""The study's run list. Counts are asserted against the spec in tests/test_analysis.py."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import rules as R
from .rules import EnvConfig

HEAD_ARMS = ("softmax", "entmax15", "sparsemax")
FIX_ARMS = ("anneal", "entmax15_eps")
ALL_ARMS = HEAD_ARMS + FIX_ARMS
# Added after the main grid, outside the spec's 165 runs: softmax with a top-95% behaviour
# policy, at every size, to test whether the sparse heads' edge is only softmax's tail.
EXTRA_ARMS = ("softmax_top",)
LAMBDAS = (0.003, 0.01, 0.03)
DEFAULT_LAMBDA = 0.01
MAIN_SEEDS = tuple(range(5))
SWEEP_SEEDS = (100, 101)  # Disjoint from the main seeds, so reported runs are not selection runs.


@dataclass(frozen=True)
class Run:
    arm: str
    env: EnvConfig
    seed: int
    lam: float
    stage: str  # "main", "lambda" or "h5"

    @property
    def name(self) -> str:
        return f"{self.stage}/{self.env.name}/{self.arm}/lam{self.lam:g}/seed{self.seed}"


def lambda_sweep() -> list[Run]:
    env = EnvConfig(30)
    return [Run(a, env, s, lam, "lambda") for a in ALL_ARMS for lam in LAMBDAS for s in SWEEP_SEEDS]


def main_grid(best_lambda: dict[str, float] | None = None, seeds=MAIN_SEEDS) -> list[Run]:
    lam = lambda arm: (best_lambda or {}).get(arm, DEFAULT_LAMBDA)
    runs = [Run(a, env, s, lam(a), "main") for a in HEAD_ARMS for env in R.ALL_SIZES for s in seeds]
    runs += [Run(a, env, s, lam(a), "main") for a in FIX_ARMS for env in R.FIX_ARM_SIZES for s in seeds]
    return runs


def trunc_runs(seeds=MAIN_SEEDS) -> list[Run]:
    """The softmax_top arm. Stored under main/ so analysis treats it as one more arm.

    Uses softmax's lambda (no sweep of its own): same Shannon bonus, same scale.
    """
    return [Run(a, env, s, DEFAULT_LAMBDA, "main") for a in EXTRA_ARMS for env in R.ALL_SIZES for s in seeds]


def h5_runs(best_lambda: dict[str, float] | None = None, seeds=MAIN_SEEDS) -> list[Run]:
    """The only runs with the opponent swap, so it cannot affect H1-H4 or the choice of lambda."""
    lam = lambda arm: (best_lambda or {}).get(arm, DEFAULT_LAMBDA)
    return [Run(a, env, s, lam(a), "h5") for a in ALL_ARMS for env in R.FIX_ARM_SIZES for s in seeds]


def find_checkpoints(runs_dir, size: str, arm: str, stage: str = "main", lam: str | None = None) -> dict:
    """{seed: final.pkl} for one cell. `lam` is a directory name such as "lam0.003"; default any."""
    cell = Path(runs_dir) / stage / size / arm
    return {int(f.parent.name[4:]): f for f in sorted(cell.glob(f"{lam or '*'}/seed*/final.pkl"))}


def lambda_cross_runs(seeds=MAIN_SEEDS) -> list[Run]:
    """The two cells the main grid lacks at K = 1,680: each sparse head at the other's lambda.

    The main grid ran entmax-1.5 at 0.01 and sparsemax at 0.003, so head and lambda are
    confounded exactly where decoys exist. Stored under lamx/, outside the spec's run count.
    """
    env = EnvConfig(30, 1680)
    return [Run(a, env, s, lam, "lamx") for a, lam in (("entmax15", 0.003), ("sparsemax", 0.01)) for s in seeds]


BC_MARGIN = 1.0  # Logits. The entmax-1.5 support is about 1.1 logits wide after BC.

SP0_CHECKPOINT_EVERY = 1  # Every pool snapshot, so the saved set is the pool's own membership.


def sp0_runs(best_lambda: dict[str, float] | None = None, seeds=MAIN_SEEDS) -> list[Run]:
    """Phase 0 of the self-play study: the P30_K0 head-arm cells again, with checkpointing on.

    The main grid saved only `final.pkl`, and pool snapshots never left device memory, so the
    lineage cannot be replayed from existing runs. Same arms, seeds and lambdas as the main
    grid's P30_K0 cells; saving consumes no randomness, so `final.json` here should reproduce
    the main grid's. Stored under sp0/, outside the spec's 165 runs.
    """
    lam = lambda arm: (best_lambda or {}).get(arm, DEFAULT_LAMBDA)
    env = EnvConfig(30)
    return [Run(a, env, s, lam(a), "sp0") for a in HEAD_ARMS for s in seeds]


# Phase 1: best responses along the lineage. Updates 50-290 are pool snapshots saved by sp0;
# "final" is the policy after the last update (381), the one sp0's final.json describes.
SP1_POINTS = ("ck_0050", "ck_0130", "ck_0210", "ck_0290", "final")
SP1_SEEDS = (0, 1, 2)
SP1_ATTACKERS = ("softmax", "warm")  # The spec's attacker (BC start) and the target's own weights.


def sp1_jobs(best_lambda: dict[str, float] | None = None) -> list[tuple[Run, str, str]]:
    """(target run, checkpoint stem, attacker) for exploitability over training time: 90 jobs."""
    return [(r, point, attacker) for r in sp0_runs(best_lambda, SP1_SEEDS) for point in SP1_POINTS
            for attacker in SP1_ATTACKERS]


# Phase 1b: the plain arms at twice the budget, to see whether entmax-1.5 is only slower to converge.
SPLONG_STEPS = 100_000_000  # 762 updates; snapshots, and so checkpoints, at 50, 70, ..., 750.
SPLONG_POINTS = ("ck_0370", "ck_0570", "final")  # 370 is sp0's last checkpoint, at ~48.5M steps.


def splong_runs(best_lambda: dict[str, float] | None = None, seeds=MAIN_SEEDS) -> list[Run]:
    """The sp0 cells again at SPLONG_STEPS, under splong/. Only total_steps differs from sp0."""
    return [Run(r.arm, r.env, r.seed, r.lam, "splong") for r in sp0_runs(best_lambda, seeds)]


def splongbr_jobs(best_lambda: dict[str, float] | None = None) -> list[tuple[Run, str, str]]:
    """Phase 1's best-response protocol against the splong runs: 54 jobs."""
    return [(r, point, attacker) for r in splong_runs(best_lambda, SP1_SEEDS) for point in SPLONG_POINTS
            for attacker in SP1_ATTACKERS]


# Phase 2. Both variants keep every snapshot on disk, like sp0, for the S3 diversity statistic.
SNAPSHOT_ALPHAS = (1.0, 1.5, 2.0)  # spmix: read-out alpha per snapshot, uniform.
LEAGUE_FRAC = 0.35  # spleague: share of opponent seats that play the league.
SPDIV_STAGES = ("spmix", "spleague")
SPDIVBR_TARGETS = ("sp0",) + SPDIV_STAGES  # sp0 is the control, so it gets the same four attackers.


def league_paths(runs_dir) -> list[Path]:
    """The shared league: lambda-sweep finals of the three head arms at P30_K0, 18 policies.

    Seeds are SWEEP_SEEDS, disjoint from every learner and every held-out evaluation opponent.
    """
    env = EnvConfig(30)
    paths = [Path(runs_dir) / r.name / "final.pkl" for r in lambda_sweep() if r.arm in HEAD_ARMS and r.env == env]
    return sorted(paths)


def spdiv_runs(stage: str, best_lambda: dict[str, float] | None = None, seeds=MAIN_SEEDS) -> list[Run]:
    """The sp0 cells with a diversified pool, under spmix/ or spleague/."""
    assert stage in SPDIV_STAGES, stage
    return [Run(r.arm, r.env, r.seed, r.lam, stage) for r in sp0_runs(best_lambda, seeds)]


def margin2_runs(seeds=MAIN_SEEDS, all_sizes: bool = False) -> list[Run]:
    """Margin BC restricted to actions the expert never takes, under margin2/.

    The first 20 are the cells of `margin_runs` (P30_K1680 and P30_K0). `all_sizes` appends the
    other five sizes, so earlier runs keep their place in the list and their shard.
    """
    runs = [Run(r.arm, r.env, r.seed, r.lam, "margin2") for r in margin_runs(seeds)]
    if all_sizes:
        done = {r.env for r in runs}
        runs += [Run(a, env, s, lam, "margin2") for a, lam in (("entmax15", 0.01), ("sparsemax", 0.003))
                 for env in R.ALL_SIZES if env not in done for s in seeds]
    return runs


def margin_runs(seeds=MAIN_SEEDS) -> list[Run]:
    """Support-margin BC for the two sparse heads, at their main-grid lambdas (first version: every
    excluded action, `--bc-margin-scope all`; it erased lift and hit and failed).

    K = 1,680 tests the fix; K = 0 checks that it costs nothing where there are no decoys.
    Stored under margin/, outside the spec's run count. Softmax is left out: the margin is a no-op for it.
    """
    envs = (EnvConfig(30, 1680), EnvConfig(30, 0))
    return [Run(a, env, s, lam, "margin") for a, lam in (("entmax15", 0.01), ("sparsemax", 0.003)) for env in envs for s in seeds]
