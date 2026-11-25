#!/usr/bin/env python
"""Head-to-head: arm A against arm B at the same table, no bots.

For each size and each seed pair (A seed i with B seed i, or every pair with --all-pairs),
plays three tables: 1 A + 3 B, 2 A + 2 B and 3 A + 1 B. Seats with the same arm share one
frozen checkpoint. Seat order is randomised per game by the env, so seat index is not a factor.

Chips are conserved apart from decoy burns, so n_A * profit_A + n_B * profit_B = -burned.

    python scripts/crossplay.py                       # entmax15 vs softmax, every main-grid size
    python scripts/crossplay.py --sizes P30_K0 P30_K1680 --games 2000
    python scripts/crossplay.py --report              # summary from files already written
    python scripts/crossplay.py --a entmax15 --tables 4   # four A copies, no B: self-play baseline

Writes runs/crossplay/<A>_vs_<B>/<size>.json (or <A>_x4/ for --tables 4), one file per size,
skipped if present.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from figgie import grid, rules as R, stats

COMPOSITIONS = (1, 2, 3)  # Number of A seats; the rest are B.


def parse_arm(spec: str):
    """"entmax15" is the main-grid cell; "entmax15@lamx/lam0.003" names a stage and lambda dir."""
    arm, _, where = spec.partition("@")
    stage, _, lam = where.partition("/")
    return arm, stage or "main", lam or None


def checkpoints(runs_dir: Path, size: str, spec: str) -> dict:
    arm, stage, lam = parse_arm(spec)
    return grid.find_checkpoints(runs_dir, size, arm, stage, lam)


def label(spec: str, temp: float = 1.0) -> str:
    """Directory-safe name for an arm spec and its evaluation temperature."""
    return spec.replace("@", "-").replace("/", "-") + ("" if temp == 1.0 else f"-T{temp:g}")


def _mean(x):
    return float(x.mean()) if x.size else None


def _se(x):
    return float(x.std() / np.sqrt(len(x))) if x.size else None


def play_size(runs_dir, size, a, b, games, all_pairs, seed, tables=COMPOSITIONS, temps=(1.0, 1.0)):
    import jax

    from figgie import match as M
    from figgie.entmax import HeadConfig
    from figgie.ppo import load_checkpoint
    from figgie.rules import EnvConfig

    ca, cb = checkpoints(runs_dir, size, a), checkpoints(runs_dir, size, b)
    if all(n == 4 for n in tables):
        cb = dict(ca)  # No B seat is used; pair each A seed with itself.
    if all_pairs:
        pairs = [(i, j) for i in ca for j in cb]
    else:
        pairs = [(i, i) for i in ca if i in cb]
    if not pairs:
        print(f"{size}: no checkpoints for both {a} and {b}, skipping.")
        return None
    loaded = {}

    def load(side, s, path):
        if (side, s) not in loaded:
            ck = load_checkpoint(path)
            head = HeadConfig(**ck["config"]["head"])._replace(temperature=float(temps[side]))
            loaded[(side, s)] = (EnvConfig(**ck["config"]["env"]), head, ck["params"], ck["alpha"])
        return loaded[(side, s)]

    rows = []
    key = jax.random.PRNGKey(seed)
    for sa, sb in pairs:
        env, head_a, params_a, alpha_a = load(0, sa, ca[sa])
        env_b, head_b, params_b, alpha_b = load(1, sb, cb[sb]) if any(n < 4 for n in tables) else (env, None, None, None)
        assert env == env_b, (env, env_b)
        for n_a in tables:
            seats = (head_a,) * n_a + (head_b,) * (4 - n_a)
            params = {i: params_a if i < n_a else params_b for i in range(4)}
            alphas = {i: alpha_a if i < n_a else alpha_b for i in range(4)}
            key, sub = jax.random.split(key)
            res = M.play(env, seats, sub, games, params, alphas)
            profit = res.profit
            pa = profit[:, :n_a].mean(axis=1)
            pb = profit[:, n_a:].mean(axis=1) if n_a < 4 else np.empty(0)
            gap = pa - pb if n_a < 4 else np.empty(0)  # Per-seat mean of A minus B, paired within each game.
            row = {
                "seed_a": sa, "seed_b": sb if n_a < 4 else None, "n_a": n_a, "games": games,
                "profit_a": _mean(pa), "profit_a_se": _se(pa),
                "profit_b": _mean(pb), "profit_b_se": _se(pb),
                "gap": _mean(gap), "gap_se": _se(gap),
                "win_a": float(res.wins[:, :n_a].sum(axis=1).mean() / n_a),
                "win_b": float(res.wins[:, n_a:].sum(axis=1).mean() / (4 - n_a)) if n_a < 4 else None,
                "burned": float(res.burned.mean()),
                "seat_a": res.summary(0),  # Behaviour of one A seat and one B seat.
                "seat_b": res.summary(n_a) if n_a < 4 else None,
            }
            rows.append(row)
            if n_a < 4:
                print(f"{size} {a}{sa} x{n_a} vs {b}{sb} x{4 - n_a}: {a} {row['profit_a']:+.2f}  {b} {row['profit_b']:+.2f}  "
                      f"gap {row['gap']:+.2f} ± {row['gap_se']:.2f}  burned {row['burned']:.2f}", flush=True)
            else:
                print(f"{size} {a}{sa} x4: per seat {row['profit_a']:+.2f}  burned {row['burned']:.2f}  "
                      f"acceptance {row['seat_a']['acceptance']:.4f}", flush=True)
    return {"a": a, "b": b, "size": size, "all_pairs": all_pairs, "rows": rows}


def report_self(out_dir: Path, a: str):
    print(f"\n4 x {a}: per-seat profit and table burn, median over seeds [95% bootstrap interval]\n")
    print("| Size | Per seat | Burned per game | Acceptance |")
    print("| --- | --- | --- | --- |")
    fmt = lambda iv: f"{iv.median:+.1f} [{iv.low:+.1f}, {iv.high:+.1f}]"
    summary = {}
    for env in R.ALL_SIZES:
        f = out_dir / f"{env.name}.json"
        if not f.exists():
            continue
        rows = [r for r in json.loads(f.read_text())["rows"] if r["n_a"] == 4]
        ip, ib = stats.bootstrap_median([r["profit_a"] for r in rows]), stats.bootstrap_median([r["burned"] for r in rows])
        acc = float(np.median([r["seat_a"]["acceptance"] for r in rows]))
        print(f"| {env.name} | {fmt(ip)} | {ib.median:.1f} [{ib.low:.1f}, {ib.high:.1f}] | {100 * acc:.2f}% |")
        summary[env.name] = {"profit": ip.__dict__, "burned": ib.__dict__, "acceptance": acc, "seeds": len(rows),
                             "burned_by_seed": {r["seed_a"]: r["burned"] for r in rows}}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out_dir}/summary.json")


def report(out_dir: Path, a: str, b: str):
    print(f"\n{a} vs {b}: per-seat profit, median over seed pairs [95% bootstrap interval]\n")
    print(f"| Size | Table | {a} per seat | {b} per seat | Gap ({a} − {b}) | Burned |")
    print("| --- | --- | --- | --- | --- | --- |")
    fmt = lambda iv: f"{iv.median:+.1f} [{iv.low:+.1f}, {iv.high:+.1f}]"
    summary = {}
    for env in R.ALL_SIZES:
        f = out_dir / f"{env.name}.json"
        if not f.exists():
            continue
        rows = json.loads(f.read_text())["rows"]
        for n_a in COMPOSITIONS:
            sel = [r for r in rows if r["n_a"] == n_a]
            if not sel:
                continue
            ia, ib, ig = (stats.bootstrap_median([r[k] for r in sel]) for k in ("profit_a", "profit_b", "gap"))
            burned = float(np.median([r["burned"] for r in sel]))
            print(f"| {env.name} | {n_a} {a} + {4 - n_a} {b} | {fmt(ia)} | {fmt(ib)} | {fmt(ig)} | {burned:.1f} |")
            summary.setdefault(env.name, {})[f"{n_a}v{4 - n_a}"] = {
                "profit_a": ia.__dict__, "profit_b": ib.__dict__, "gap": ig.__dict__, "burned": burned, "pairs": len(sel)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out_dir}/summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="entmax15", help='Arm, or arm@stage/lamdir such as "entmax15@lamx/lam0.003".')
    ap.add_argument("--b", default="softmax")
    ap.add_argument("--temp-a", type=float, default=1.0, help="Evaluation temperature for A seats (0 = argmax).")
    ap.add_argument("--temp-b", type=float, default=1.0)
    ap.add_argument("--sizes", nargs="*", default=[e.name for e in R.ALL_SIZES])
    ap.add_argument("--games", type=int, default=10_000, help="Games per table (SE about $0.5 at 10,000).")
    ap.add_argument("--all-pairs", action="store_true", help="Every A seed against every B seed (25 pairs, not 5).")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="Replay sizes that already have a file.")
    ap.add_argument("--report", action="store_true", help="Only print the summary from existing files.")
    ap.add_argument("--tables", type=int, nargs="*", default=list(COMPOSITIONS),
                    help="Numbers of A seats per table: 1-3 mix A and B; 4 alone is four A copies (B unused).")
    args = ap.parse_args()
    tables = tuple(args.tables)
    self_play = tables == (4,)
    if 4 in tables and not self_play:
        ap.error("--tables 4 must be used alone; it writes to its own directory.")

    runs_dir = Path(args.runs_dir)
    la, lb = label(args.a, args.temp_a), label(args.b, args.temp_b)
    out_dir = runs_dir / "crossplay" / (f"{la}_x4" if self_play else f"{la}_vs_{lb}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.report:
        for size in args.sizes:
            f = out_dir / f"{size}.json"
            if f.exists() and not args.force:
                print(f"{size}: already done, skipping.")
                continue
            result = play_size(runs_dir, size, args.a, args.b, args.games, args.all_pairs, args.seed, tables,
                               (args.temp_a, args.temp_b))
            if result:
                f.write_text(json.dumps(result, indent=2))
    if self_play:
        report_self(out_dir, la)
    else:
        report(out_dir, la, lb)


if __name__ == "__main__":
    main()
