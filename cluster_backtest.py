"""Backtest the shared 4,096-GPU cluster on real CAISO prices.

Run ``python backtest.py download`` first, then ``python cluster_backtest.py``.

Each sample submits the example job mix as one batch. The scheduler sees only
the prices published at that moment, and the plan is billed at actual prices.
Samples are 79 hours apart. That step shares no factor with the 168 hours in a
week, so submissions spread evenly over every hour of the week.

Capped plans that reach the solver's time limit depend slightly on computer
speed, so a rerun can differ in the last digits.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import backtest
from cluster_solver import (
    DEFAULT_POWER_LIMIT_PCT,
    ClusterPlan,
    ClusterSpec,
    baseline_modes,
    build_modes,
    evaluate_plan,
    example_jobs,
    optimize_cluster,
)
from hardware import (
    DEFAULT_CLUSTER_UNITS,
    DEFAULT_HARDWARE,
    DEFAULT_IDLE_POWER_PCT,
    DEFAULT_RESTART_MINUTES,
    DEFAULT_RESTART_POWER_PCT,
    build_cluster,
)

STEP_HOURS = 79
LIMITS_PCT = (DEFAULT_POWER_LIMIT_PCT, 100.0)
POLICIES = {
    "queue": "Queue, start as early as possible",
    "pausing": "VoltEdge, pausing only",
    "capping": "VoltEdge, pausing and power caps",
}


def build_spec(limit_pct: float, power_capping: bool) -> ClusterSpec:
    cluster = build_cluster(DEFAULT_HARDWARE, DEFAULT_CLUSTER_UNITS)
    return ClusterSpec(
        nodes=cluster.units,
        node_kw=cluster.meter_kw / cluster.units,
        power_limit_kw=cluster.meter_kw * limit_pct / 100.0,
        idle_share=DEFAULT_IDLE_POWER_PCT / 100.0,
        restart_share=DEFAULT_RESTART_POWER_PCT / 100.0,
        restart_minutes=DEFAULT_RESTART_MINUTES,
        modes=build_modes(DEFAULT_HARDWARE, power_capping),
    )


def _measure(plan: ClusterPlan, billed: ClusterPlan) -> dict:
    modes = [mode for job in plan.jobs for mode in job.modes if mode is not None]
    return {
        "cost": billed.cost_usd,
        "energy": billed.energy_kwh,
        "unfinished": sum(plan.unfinished_node_hours.values()),
        "pauses": sum(max(job.starts - 1, 0) for job in plan.jobs),
        "capped_pct": 100.0 * sum(mode != "full" for mode in modes) / len(modes),
        "gap": plan.optimality_gap_usd,
        "status": plan.solver_status,
    }


def run_sample(sample: tuple[list[float], list[float]]) -> dict[str, dict]:
    """Schedule one batch under every limit and policy."""
    seen, actual = sample
    jobs = example_jobs(DEFAULT_CLUSTER_UNITS)
    carbon = [0.0] * len(seen)
    result = {}
    for limit in LIMITS_PCT:
        for policy in POLICIES:
            spec = build_spec(limit, policy == "capping")
            if policy == "queue":
                plan = evaluate_plan(jobs, baseline_modes(jobs, spec, len(seen)), spec, seen, carbon)
            else:
                plan = optimize_cluster(jobs, spec, seen, carbon)
            billed = evaluate_plan(jobs, [job.modes for job in plan.jobs], spec, actual, carbon)
            result[f"{limit:g}/{policy}"] = _measure(plan, billed)
    return result


def _interval(base: np.ndarray, cost: np.ndarray) -> list[float]:
    """95% bootstrap interval for savings on the total bill."""
    picks = np.random.default_rng(0).integers(0, len(base), (4000, len(base)))
    savings = 100.0 * (1.0 - cost[picks].sum(axis=1) / base[picks].sum(axis=1))
    return [round(float(value), 1) for value in np.percentile(savings, (2.5, 97.5))]


def summarize(samples: list[dict[str, dict]]) -> list[dict]:
    rows = []
    for limit in LIMITS_PCT:
        base = np.array([sample[f"{limit:g}/queue"]["cost"] for sample in samples])
        for policy, label in POLICIES.items():
            items = [sample[f"{limit:g}/{policy}"] for sample in samples]
            cost = np.array([item["cost"] for item in items])
            gaps = [item["gap"] for item in items if item["gap"] is not None]
            rows.append(
                {
                    "limit_pct": limit,
                    "policy": policy,
                    "label": label,
                    "mean_cost_usd": round(float(cost.mean()), 2),
                    "savings_pct": round(100.0 * (1.0 - float(cost.sum() / base.sum())), 1),
                    "savings_interval_pct": _interval(base, cost),
                    "mean_energy_mwh": round(float(np.mean([item["energy"] for item in items])) / 1000.0, 2),
                    "mean_pauses_per_batch": round(float(np.mean([item["pauses"] for item in items])), 2),
                    "capped_hours_pct": round(float(np.mean([item["capped_pct"] for item in items])), 1),
                    "batches_unfinished": sum(item["unfinished"] > 0.01 for item in items),
                    "stopped_at_time_limit": sum(item["status"] == "time_limit" for item in items),
                    "mean_gap_usd": round(float(np.mean(gaps)), 2) if gaps else None,
                    "max_gap_usd": round(float(np.max(gaps)), 2) if gaps else None,
                }
            )
    return rows


def render_markdown(report: dict) -> str:
    lines = [
        "# Shared cluster results",
        "",
        "Generated by `python cluster_backtest.py`. Do not edit by hand. "
        "See [the method](../cluster.md) for definitions and limits.",
        "",
        f"* Cluster: {report['nodes']} H100 nodes, {report['gpus']:,} GPUs, {report['meter_mw']:.2f} MW at the meter "
        "with every node at full speed.",
        f"* Samples: {report['batches']} batches of 8 jobs, one every {STEP_HOURS} hours, "
        f"{report['start']} up to, but not including, {report['end']}.",
        "* Costs cover the whole cluster for 24 hours, including idle nodes.",
        "* Savings compare each policy with the queue under the same power limit.",
        "",
        "| Power limit | Policy | Cost per batch | Saved | 95% interval | Energy | Pauses per batch | Capped hours |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in report["rows"]:
        queue = row["policy"] == "queue"
        low, high = row["savings_interval_pct"]
        lines.append(
            f"| {row['limit_pct']:g}% | {row['label']} | ${row['mean_cost_usd']:,.0f} | "
            f"{'baseline' if queue else str(row['savings_pct']) + '%'} | {'' if queue else f'{low}% to {high}%'} | "
            f"{row['mean_energy_mwh']:.1f} MWh | {row['mean_pauses_per_batch']:.2f} | {row['capped_hours_pct']:.0f}% |"
        )
    lines += ["", "The interval describes sampling error only, not uncertainty in the assumptions.", "",
              "## Did every batch finish, and how close to optimal are the plans?", "",
              "| Power limit | Policy | Batches with unfinished work | Solves stopped at the time limit | Mean gap | Largest gap |",
              "|---|---|---|---|---|---|"]
    for row in report["rows"]:
        if row["policy"] != "queue":
            lines.append(
                f"| {row['limit_pct']:g}% | {row['label']} | {row['batches_unfinished']} | {row['stopped_at_time_limit']} | "
                f"${row['mean_gap_usd']:,.2f} | ${row['max_gap_usd']:,.2f} |"
            )
        else:
            lines.append(f"| {row['limit_pct']:g}% | {row['label']} | {row['batches_unfinished']} | | | |")
    lines += ["", "The gap is the largest possible distance between a plan's cost and the best possible cost, "
              "at the prices known when the plan was made.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=backtest.DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=backtest.DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    times, prices = backtest.load_history(backtest.DEFAULT_START, backtest.DEFAULT_END, args.data_dir)
    windows = backtest.build_windows(times, prices)
    chosen = range(0, len(windows.local_times), STEP_HOURS)
    samples = [(windows.seen[i].tolist(), windows.actual[i].tolist()) for i in chosen]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(run_sample, samples))
    cluster = build_cluster(DEFAULT_HARDWARE, DEFAULT_CLUSTER_UNITS)
    report = {
        "nodes": cluster.units,
        "gpus": cluster.gpu_count,
        "meter_mw": round(cluster.meter_kw / 1000.0, 3),
        "batches": len(samples),
        "start": backtest.DEFAULT_START.isoformat(),
        "end": backtest.DEFAULT_END.isoformat(),
        "rows": summarize(results),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "cluster.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    text = render_markdown(report)
    (args.output_dir / "cluster.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
