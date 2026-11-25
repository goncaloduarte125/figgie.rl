#!/usr/bin/env python
"""Phase 6: a verdict and a figure for each of H1-H5, from whatever runs exist.

A hypothesis counts as supported only if its 95% bootstrap interval over seeds excludes
the softmax arm's value at the relevant size. Writes runs/report/verdicts.json, summary.md
and one PNG per hypothesis.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from figgie import grid, stats
from figgie import rules as R
from figgie.rules import EnvConfig

ALPHA = {"softmax": 1.0, "entmax15": 1.5, "sparsemax": 2.0}
COLOURS = {"softmax": "#4C72B0", "entmax15": "#DD8452", "sparsemax": "#C44E52", "anneal": "#55A868", "entmax15_eps": "#8172B3", "softmax_top": "#937860"}
RESOLUTION = [c for c in R.RESOLUTION_SWEEP]
PADDING = [c for c in R.PADDING_SWEEP]


def load_runs(runs_dir: Path, stage: str = "main") -> list[dict]:
    """Every finished run of a stage on disk, keyed by its directory layout."""
    runs = []
    for final in sorted((runs_dir / stage).glob("*/*/*/*/final.json")):
        d = final.parent
        size, arm, _, seed = d.parts[-4:]
        p, k = size.split("_")
        run = {
            "dir": d,
            "env": EnvConfig(int(p[1:]), int(k[1:])),
            "arm": arm,
            "seed": int(seed[4:]),
            "final": json.loads(final.read_text()),
        }
        records = [json.loads(line) for line in (d / "metrics.jsonl").read_text().splitlines()]
        run["evals"] = [r for r in records if r["type"] == "eval"]
        run["updates"] = [r for r in records if r["type"] == "update"]
        for name, key in (("eval.json", "eval"), ("br/best_response.json", "br")):
            f = d / name
            run[key] = json.loads(f.read_text()) if f.exists() else None
        runs.append(run)
    return runs


def by_cell(runs):
    cells = defaultdict(list)
    for r in runs:
        cells[(r["env"], r["arm"])].append(r)
    return cells


def _curve(run, swap_only_pre=True):
    """(steps, return) up to the swap, so that H1 is not measured on the changed opponents."""
    evals = run["evals"]
    swap_at = next((u["env_steps"] for u in run["updates"] if u.get("swapped")), None)
    if swap_only_pre and swap_at is not None:
        evals = [e for e in evals if e["env_steps"] < swap_at]
    return [e["env_steps"] for e in evals], [e["pool"]["profit"] for e in evals]


def h1(cells, out):
    """Steps to reach softmax's level, per size. Softmax's target is its best pre-swap level."""
    rows = {}
    for env in R.ALL_SIZES:
        soft = cells.get((env, "softmax"), [])
        if not soft:
            continue
        # The target is softmax's return at the end of the pre-swap window.
        target = np.median([np.mean(_curve(r)[1][-3:]) for r in soft if _curve(r)[1]])
        for arm in ("softmax", "entmax15", "sparsemax"):
            per_seed = []
            for r in cells.get((env, arm), []):
                s, y = _curve(r)
                hit = stats.steps_to_reach(s, y, target)
                per_seed.append(hit if hit is not None else (s[-1] * 1.5 if s else None))  # Censored.
            rows[(env, arm)] = per_seed
    verdicts = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, sweep, title in ((axes[0], RESOLUTION, "Resolution sweep"), (axes[1], PADDING, "Padding sweep")):
        sizes = [e.num_actions for e in sweep]
        for arm in ("entmax15", "sparsemax"):
            gaps_by_size, meds, lows, highs, xs = [], [], [], [], []
            for e, size in zip(sweep, sizes):
                soft, ent = rows.get((e, "softmax")), rows.get((e, arm))
                if not soft or not ent:
                    continue
                soft_med = np.median([v for v in soft if v is not None])
                gaps = [soft_med - v for v in ent if v is not None]
                iv = stats.bootstrap_median(gaps)
                gaps_by_size.append(gaps)
                xs.append(size)
                meds.append(iv.median)
                lows.append(iv.low)
                highs.append(iv.high)
            if xs:
                ax.errorbar(xs, np.array(meds) / 1e6, yerr=[(np.array(meds) - lows) / 1e6, (np.array(highs) - meds) / 1e6],
                            label=arm, marker="o", color=COLOURS[arm], capsize=3)
                verdicts[f"{title}/{arm}"] = _h1_verdict(xs, gaps_by_size, meds, lows, highs)
        ax.set_xscale("log")
        ax.set_xlabel("|A|")
        ax.set_title(title)
        ax.axhline(0, color="grey", lw=1)
    axes[0].set_ylabel("Steps saved vs softmax (millions)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "h1_sample_efficiency.png", dpi=150)
    plt.close(fig)
    return verdicts


def _h1_verdict(xs, gaps_by_size, meds, lows, highs):
    trend = stats.bootstrap_slope(np.log(xs), gaps_by_size)
    largest_positive = lows[-1] > 0
    grows = trend.n > 0 and trend.low > 0
    falsified = highs[-1] < 0 or (trend.n > 0 and trend.high < 0)
    verdict = "supported" if (largest_positive and grows) else ("falsified" if falsified else "inconclusive")
    return {"verdict": verdict, "sizes": xs, "median_gap": meds, "low": lows, "high": highs,
            "slope_per_log_size": trend.median, "slope_low": trend.low, "slope_high": trend.high}


def h2(cells, out):
    results = {}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    env = EnvConfig(30)
    for arm in ("softmax", "entmax15", "sparsemax"):
        evals = [r["eval"]["band"] for r in cells.get((env, arm), []) if r["eval"]]
        if not evals:
            continue
        coverage = stats.bootstrap_median([e["coverage"] for e in evals])
        fv_corr = stats.bootstrap_median([e["fv_mid_corr"] for e in evals])
        narrowing = stats.bootstrap_median([e["width_vs_posterior_entropy_corr"] for e in evals])
        results[arm] = {
            "coverage": coverage.__dict__, "fv_mid_corr": fv_corr.__dict__, "width_entropy_corr": narrowing.__dict__,
            "mean_width": float(np.median([e["mean_width"] for e in evals])),
        }
        ticks = evals[0]["ticks"]
        axes[0].plot(ticks, np.nanmedian([e["width_by_tick"] for e in evals], axis=0), label=arm, color=COLOURS[arm], marker="o", ms=3)
        axes[1].plot(ticks, np.nanmedian([e["coverage_by_tick"] for e in evals], axis=0), label=arm, color=COLOURS[arm], marker="o", ms=3)
        axes[2].plot(np.median([e["entropy_by_tick"] for e in evals], axis=0),
                     np.nanmedian([e["width_by_tick"] for e in evals], axis=0), label=arm, color=COLOURS[arm], marker="o", ms=3)
    axes[0].set(xlabel="tick", ylabel="Band width ($)", title="Width over game time")
    axes[1].set(xlabel="tick", ylabel="P(fair value in band)", title="Coverage over game time")
    axes[2].set(xlabel="Posterior entropy (nats)", ylabel="Band width ($)", title="Width vs certainty")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "h2_value_band.png", dpi=150)
    plt.close(fig)
    verdicts = {}
    for arm in ("entmax15", "sparsemax"):
        if arm in results:
            related = results[arm]["fv_mid_corr"]["low"] > 0
            narrows = results[arm]["width_entropy_corr"]["low"] > 0
            unrelated = results[arm]["fv_mid_corr"]["high"] <= 0
            no_narrow = results[arm]["width_entropy_corr"]["high"] <= 0
            verdicts[arm] = "supported" if related and narrows else ("falsified" if unrelated or no_narrow else "inconclusive")
    return {"verdicts": verdicts, "detail": results}


def _flat_in_alpha(points):
    """points: {alpha: per-seed values}. Interval on the slope in alpha."""
    alphas = sorted(points)
    return stats.bootstrap_slope(alphas, [points[a] for a in alphas])


def h3(cells, out):
    env = EnvConfig(30)
    panels = {"goal_leak": "Goal suit", "hand_leak": "Own hand"}
    result = {}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, (key, label) in zip(axes, panels.items()):
        points = {}
        for arm, a in ALPHA.items():
            vals = [r["eval"]["leakage"][key] for r in cells.get((env, arm), []) if r["eval"] and "leakage" in r["eval"]]
            if vals:
                points[a] = vals
                iv = stats.bootstrap_median(vals)
                ax.errorbar([a], [iv.median], yerr=[[iv.median - iv.low], [iv.high - iv.median]], marker="o", color=COLOURS[arm], capsize=3, label=arm)
        if len(points) >= 2:
            trend = _flat_in_alpha(points)
            verdict = "supported" if trend.low > 0 else ("falsified" if trend.low <= 0 <= trend.high or trend.high < 0 else "inconclusive")
            result[key] = {"verdict": verdict, "slope": trend.median, "low": trend.low, "high": trend.high}
        ax.set(xlabel="alpha", ylabel="Accuracy above public probe", title=label)
        ax.axhline(0, color="grey", lw=1)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "h3_leakage.png", dpi=150)
    plt.close(fig)
    return result


def h4(cells, out):
    result = {}
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, env in enumerate(R.FIX_ARM_SIZES):
        points = {}
        for arm, a in ALPHA.items():
            vals = [r["br"]["profit"] for r in cells.get((env, arm), []) if r["br"]]
            if vals:
                points[a] = vals
        fix = {arm: [r["br"]["profit"] for r in cells.get((env, arm), []) if r["br"]] for arm in ("anneal",)}
        entry = {}
        if len(points) >= 2:
            trend = _flat_in_alpha(points)
            entry.update(slope=trend.median, low=trend.low, high=trend.high, higher_alpha_more_exploitable=bool(trend.low > 0))
        anneal = stats.bootstrap_median(fix["anneal"])
        if anneal.n and points.get(2.0):
            sparse = stats.bootstrap_median(points[2.0])
            entry["anneal_reduces_vs_sparsemax"] = bool(anneal.high < sparse.low)
        if entry:
            entry["verdict"] = (
                "supported" if entry.get("higher_alpha_more_exploitable") and entry.get("anneal_reduces_vs_sparsemax")
                else "falsified" if entry.get("higher_alpha_more_exploitable") is False or entry.get("anneal_reduces_vs_sparsemax") is False
                else "inconclusive"
            )
            result[env.name] = entry
        for arm in ("softmax", "entmax15", "sparsemax", "anneal", "entmax15_eps"):
            vals = [r["br"]["profit"] for r in cells.get((env, arm), []) if r["br"]]
            if vals:
                iv = stats.bootstrap_median(vals)
                x = i + 0.15 * list(COLOURS).index(arm) - 0.3
                ax.errorbar([x], [iv.median], yerr=[[iv.median - iv.low], [iv.high - iv.median]], marker="o", color=COLOURS[arm], capsize=3, label=arm if i == 0 else None)
    ax.set_xticks(range(3), [e.name for e in R.FIX_ARM_SIZES])
    ax.set_ylabel("Best-response chips per game")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "h4_exploitability.png", dpi=150)
    plt.close(fig)
    return result


def _share(u):
    """Support as a share of legal actions, so sizes with different |A| are comparable."""
    return u["support"] / max(u["legal"], 1.0)


def _fraction_support(run):
    return [u["env_steps"] for u in run["updates"]], [_share(u) for u in run["updates"]]


def h5(cells, out):
    result = {}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, env in zip(axes, R.FIX_ARM_SIZES):
        entry = {}
        for arm in COLOURS:
            runs = cells.get((env, arm), [])
            if not runs:
                continue
            curves = np.array([_fraction_support(r)[1] for r in runs if r["updates"]])
            steps = np.array(_fraction_support(runs[0])[0]) / 1e6
            ax.plot(steps, np.median(curves, axis=0), label=arm, color=COLOURS[arm])
            pre, post = [], []
            for r in runs:
                u = r["updates"]
                swap = next((i for i, x in enumerate(u) if x.get("swapped")), None)
                if swap is None or swap < 5:
                    continue
                pre.append(np.mean([_share(x) for x in u[swap - 5 : swap]]))
                post.append(np.mean([_share(x) for x in u[-5:]]))
            first = [np.mean([_share(x) for x in r["updates"][:5]]) for r in runs]
            before = stats.bootstrap_median(pre)
            after = stats.bootstrap_median(post)
            # All support values are shares of legal actions (0 to 1), not action counts.
            entry[arm] = {
                "support_start": float(np.median(first)),
                "support_before_swap": before.__dict__,
                "support_end": after.__dict__,
                "collapsed": bool(before.n and before.high < 0.5 * np.median(first)),
                "recovered": bool(after.n and before.n and after.low > before.high),
            }
        ax.set(title=env.name, xlabel="Env steps (millions)")
        ax.axvline(0.6 * 50, color="grey", ls="--", lw=1)
        result[env.name] = entry
        for arm in ("entmax15", "sparsemax"):
            if arm in entry:
                e = entry[arm]
                entry[arm]["verdict"] = "supported" if e["collapsed"] and not e["recovered"] else "falsified"
    axes[0].set_ylabel("Support as a share of legal actions")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "h5_support.png", dpi=150)
    plt.close(fig)
    return result


def truncated_softmax(cells, out):
    """Final-return gaps against softmax trained with a top-95% behaviour policy.

    If entmax and sparsemax still beat softmax_top, their edge is not just softmax's tail.
    """
    result = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, sweep, title in ((axes[0], RESOLUTION, "Resolution sweep"), (axes[1], PADDING, "Padding sweep")):
        for arm in ("softmax", "entmax15", "sparsemax"):
            xs, meds, lows, highs = [], [], [], []
            for env in sweep:
                top = [r["final"]["pool"]["profit"] for r in cells.get((env, "softmax_top"), [])]
                vals = [r["final"]["pool"]["profit"] for r in cells.get((env, arm), [])]
                if not top or not vals:
                    continue
                ref = float(np.median(top))
                iv = stats.bootstrap_median([v - ref for v in vals])
                result.setdefault(env.name, {"softmax_top": stats.bootstrap_median(top).__dict__})[f"{arm}_minus_softmax_top"] = iv.__dict__
                xs.append(env.num_actions)
                meds.append(iv.median)
                lows.append(iv.low)
                highs.append(iv.high)
            if xs:
                ax.errorbar(xs, meds, yerr=[np.array(meds) - lows, np.array(highs) - meds], label=arm, marker="o", color=COLOURS[arm], capsize=3)
        ax.set_xscale("log")
        ax.set(xlabel="|A|", title=title)
        ax.axhline(0, color="grey", lw=1)
    axes[0].set_ylabel("Final return minus softmax_top ($/game)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "h1_vs_truncated_softmax.png", dpi=150)
    plt.close(fig)
    return result


def returns_table(cells):
    rows = []
    for env in R.ALL_SIZES:
        for arm in grid.ALL_ARMS + grid.EXTRA_ARMS:
            runs = cells.get((env, arm), [])
            if not runs:
                continue
            pool = stats.bootstrap_median([r["final"]["pool"]["profit"] for r in runs])
            bayes = stats.bootstrap_median([r["final"]["bayes3"]["profit"] for r in runs])
            rows.append({"size": env.name, "actions": env.num_actions, "arm": arm, "seeds": pool.n, "pool": pool.__dict__, "bayes3": bayes.__dict__})
    return rows


def _write_markdown(path, verdicts, table, n_runs):
    lines = ["# Figgie: results", "", f"{n_runs} main-grid runs loaded.", "", "## Verdicts", "", "```json", json.dumps(verdicts["summary"], indent=2), "```", "", "## Return (median and 95% interval over seeds)", ""]
    lines += ["| Size | |A| | Arm | Seeds | vs FV+Bayes+MM | vs 3×Bayes |", "| --- | --- | --- | --- | --- | --- |"]
    for r in table:
        p, b = r["pool"], r["bayes3"]
        lines.append(
            f"| {r['size']} | {r['actions']} | {r['arm']} | {r['seeds']} | {p['median']:+.1f} [{p['low']:+.1f}, {p['high']:+.1f}] | {b['median']:+.1f} [{b['low']:+.1f}, {b['high']:+.1f}] |"
        )
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args()
    runs_dir = Path(args.runs_dir)
    out = runs_dir / "report"
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(runs_dir)
    if not runs:
        raise SystemExit(f"No finished main-grid runs under {runs_dir}/main.")
    cells = by_cell(runs)
    results = {"H1": h1(cells, out), "H2": h2(cells, out), "H3": h3(cells, out), "H4": h4(cells, out), "H5": h5(by_cell(load_runs(runs_dir, "h5")), out)}
    summary = {
        "H1": {k: v["verdict"] for k, v in results["H1"].items()},
        "H2": results["H2"]["verdicts"],
        "H3": {k: v["verdict"] for k, v in results["H3"].items()},
        "H4": {k: v["verdict"] for k, v in results["H4"].items()},
        "H5": {size: {arm: e["verdict"] for arm, e in d.items() if "verdict" in e} for size, d in results["H5"].items()},
    }
    results["vs_softmax_top"] = truncated_softmax(cells, out)
    summary["vs_softmax_top"] = {
        size: {k.removesuffix("_minus_softmax_top"): round(v["median"], 1) for k, v in d.items() if k.endswith("_minus_softmax_top")}
        for size, d in results["vs_softmax_top"].items()
    }
    results["summary"] = summary
    table = returns_table(cells)
    (out / "verdicts.json").write_text(json.dumps(results, indent=2, default=str))
    _write_markdown(out / "summary.md", results, table, len(runs))
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out}/summary.md, verdicts.json and figures.")


if __name__ == "__main__":
    main()
