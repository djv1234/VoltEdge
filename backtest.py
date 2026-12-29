"""Backtest the VoltEdge scheduler on historical CAISO day-ahead prices.

    python backtest.py download
    python backtest.py run

``download`` saves hourly prices, one CSV per month, and skips months that are
already complete. ``run`` replays one job submission for every hour in the
window and writes ``summary.json``, ``results.md``, and ``monthly_cost.png``.

Four policies are compared on the same job:

* ``run_now``: start immediately and never pause. This is the baseline.
* ``one_block``: wait for the cheapest unbroken block, never pause.
* ``voltedge``: choose the cheapest hours, weighing every pause, as the app does.
* ``perfect_foresight``: the same choice with every price known in advance.

``one_block`` and ``voltedge`` see only the prices CAISO had published at the
time of submission. Hours that were still unpublished reuse the price of the
same hour one day earlier, which is what ``live_provider.py`` does. Every policy
is then billed at the actual price.

Each policy is replayed under several power assumptions, from "paused servers use
nothing and restarts are free" to a worst case. Costs cover the full 24-hour
window, because a cluster that stays on draws idle power before and after the job.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Sequence
from zoneinfo import ZoneInfo

import numpy as np

from live_provider import DEFAULT_CAISO_NODE, fetch_caiso_day_ahead_prices
from hardware import (
    DEFAULT_IDLE_POWER_PCT,
    DEFAULT_RESTART_MINUTES,
    DEFAULT_RESTART_POWER_PCT,
    HARDWARE,
    build_cluster,
)
from solver import find_starts, solve_dynamic_program

MARKET_ZONE = ZoneInfo("America/Los_Angeles")
HORIZON = 24
# CAISO aims to publish the next day's day-ahead prices by 13:00 Pacific, but it is
# sometimes late. The later hour is a stress test, not a measured delay.
PUBLICATION_HOUR = 13
LATE_PUBLICATION_HOUR = 16
# 36 complete months, the most recent available when the backtest was written.
DEFAULT_START = date(2023, 12, 1)
DEFAULT_END = date(2026, 12, 1)
DEFAULT_JOB_HOURS = (4, 6, 8, 12)
DEFAULT_DATA_DIR = Path("data/caiso_day_ahead")
DEFAULT_OUTPUT_DIR = Path("docs/backtest")
CHART_JOB_HOURS = 6
# Whole units closest to 256 GPUs.
EXAMPLE_CLUSTERS = (("H100", 32), ("B200", 32), ("GB200_NVL72", 4), ("GB300_NVL72", 4))
POLICIES = ("run_now", "one_block", "voltedge", "perfect_foresight")

PriceFetcher = Callable[[str, datetime, datetime], dict[datetime, float]]


@dataclass(frozen=True)
class PowerAssumptions:
    """Idle and restart behavior, as shares of training power."""

    key: str
    label: str
    idle: float
    restart: float
    restart_minutes: float


_IDLE = DEFAULT_IDLE_POWER_PCT / 100.0
_RESTART = DEFAULT_RESTART_POWER_PCT / 100.0
JOB_ENERGY_ONLY = PowerAssumptions("job_energy_only", "Job energy only: no idle power, free restarts", 0.0, 0.0, 0.0)
DEFAULT_POWER = PowerAssumptions(
    "default",
    f"Default: idle {_IDLE:.0%}, {DEFAULT_RESTART_MINUTES:g} min restarts at {_RESTART:.0%}",
    _IDLE, _RESTART, DEFAULT_RESTART_MINUTES,
)
SCENARIOS = (
    JOB_ENERGY_ONLY,
    PowerAssumptions("idle_only", f"Idle {_IDLE:.0%}, free restarts", _IDLE, 0.0, 0.0),
    PowerAssumptions("short_restart", f"Idle {_IDLE:.0%}, 6.5 min restarts at {_RESTART:.0%}", _IDLE, _RESTART, 6.5),
    DEFAULT_POWER,
    PowerAssumptions("long_restart", f"Idle {_IDLE:.0%}, 31 min restarts at {_RESTART:.0%}", _IDLE, _RESTART, 31.0),
    PowerAssumptions("worst_case", f"Worst case: idle {_IDLE:.0%}, 31 min restarts at 100%", _IDLE, 1.0, 31.0),
)


class BacktestDataError(RuntimeError):
    """Raised when the price history is missing, duplicated, or incomplete."""


def market_midnight(day: date) -> datetime:
    """Return the UTC instant at which a Pacific market day starts."""
    return datetime(day.year, day.month, day.day, tzinfo=MARKET_ZONE).astimezone(timezone.utc)


def month_starts(start: date, end: date) -> list[date]:
    """First day of every month in ``[start, end)``. Both must be month starts."""
    if start.day != 1 or end.day != 1 or start >= end:
        raise ValueError("Start and end must be the first day of a month, with start before end.")
    months = []
    current = start
    while current < end:
        months.append(current)
        current = _next_month(current)
    return months


def _next_month(day: date) -> date:
    return date(day.year + day.month // 12, day.month % 12 + 1, 1)


def _expected_hours(start: datetime, end: datetime) -> list[datetime]:
    return [start + timedelta(hours=offset) for offset in range(int((end - start) / timedelta(hours=1)))]


def _month_path(data_dir: Path, node: str, month: date) -> Path:
    return data_dir / node / f"{month:%Y-%m}.csv"


def _read_month(path: Path, month: date) -> dict[datetime, float]:
    """Read one month and require exactly one finite price for every hour."""
    prices: dict[datetime, float] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            timestamp = datetime.fromisoformat(row["timestamp_utc"])
            price = float(row["lmp_usd_mwh"])
            if timestamp in prices or not math.isfinite(price):
                raise BacktestDataError(f"{path} has a duplicate or invalid price at {timestamp}.")
            prices[timestamp] = price
    expected = _expected_hours(market_midnight(month), market_midnight(_next_month(month)))
    if sorted(prices) != expected:
        missing = len(set(expected) - set(prices))
        raise BacktestDataError(f"{path} does not cover {month:%Y-%m} exactly: {missing} hours are missing.")
    return prices


def download_history(
    start: date,
    end: date,
    data_dir: Path = DEFAULT_DATA_DIR,
    node: str = DEFAULT_CAISO_NODE,
    fetcher: PriceFetcher = fetch_caiso_day_ahead_prices,
    retries: int = 3,
    retry_wait_seconds: float = 20.0,
) -> None:
    """Download every month in ``[start, end)`` that is not already complete on disk."""
    for month in month_starts(start, end):
        path = _month_path(data_dir, node, month)
        if path.exists():
            _read_month(path, month)
            continue
        first, last = market_midnight(month), market_midnight(_next_month(month))
        for attempt in range(1, retries + 1):
            try:
                fetched = fetcher(node, first, last)
                break
            except Exception:
                if attempt == retries:
                    raise
                time.sleep(retry_wait_seconds * attempt)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Validate a temporary file first, so a partial month never looks complete.
        partial = path.with_suffix(".partial")
        with partial.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["timestamp_utc", "lmp_usd_mwh"])
            for timestamp in sorted(fetched):
                if first <= timestamp < last:
                    writer.writerow([timestamp.isoformat(), fetched[timestamp]])
        _read_month(partial, month)
        partial.replace(path)
        print(f"Saved {path}", flush=True)


def load_history(
    start: date, end: date, data_dir: Path = DEFAULT_DATA_DIR, node: str = DEFAULT_CAISO_NODE
) -> tuple[list[datetime], np.ndarray]:
    """Return a gap-free hourly history as (UTC timestamps, prices)."""
    prices: dict[datetime, float] = {}
    for month in month_starts(start, end):
        path = _month_path(data_dir, node, month)
        if not path.exists():
            raise BacktestDataError(f"{path} is missing. Run: python backtest.py download")
        prices.update(_read_month(path, month))
    times = sorted(prices)
    return times, np.array([prices[timestamp] for timestamp in times])


def visible_prices(
    times: Sequence[datetime], prices: np.ndarray, index: int, publication_hour: int = PUBLICATION_HOUR
) -> np.ndarray:
    """Prices a scheduler could use at submission hour ``index``, without look-ahead."""
    submitted = times[index].astimezone(MARKET_ZONE)
    last_published_day = submitted.date() + timedelta(days=1 if submitted.hour >= publication_hour else 0)
    window = prices[index : index + HORIZON].copy()
    for offset in range(HORIZON):
        if times[index + offset].astimezone(MARKET_ZONE).date() > last_published_day:
            window[offset] = prices[index + offset - 24]
    return window


@dataclass(frozen=True)
class Windows:
    """Every submission: what the scheduler saw, and what prices turned out to be."""

    local_times: list[datetime]
    seen: np.ndarray
    actual: np.ndarray


def build_windows(
    times: Sequence[datetime], prices: np.ndarray, publication_hour: int = PUBLICATION_HOUR
) -> Windows:
    """One window for every hour that has a day of history and a full day ahead."""
    indexes = range(24, len(prices) - HORIZON + 1)
    if not indexes:
        raise BacktestDataError("The price history is too short for a single submission.")
    return Windows(
        local_times=[times[index].astimezone(MARKET_ZONE) for index in indexes],
        seen=np.stack([visible_prices(times, prices, index, publication_hour) for index in indexes]),
        actual=np.stack([prices[index : index + HORIZON] for index in indexes]),
    )


def _coefficients(prices: np.ndarray, power: PowerAssumptions) -> tuple[np.ndarray, np.ndarray]:
    """Cost per MW of running each hour instead of idling, and of starting in it."""
    # As in solver.py, restarts earn nothing when prices are negative.
    before = np.maximum(np.concatenate([prices[:, :1], prices[:, :-1]], axis=1), 0.0)
    start = (power.restart - power.idle) * power.restart_minutes / 60.0 * before
    return (1.0 - power.idle) * prices, start


def _starts(masks: np.ndarray) -> np.ndarray:
    """Matrix version of ``solver.find_starts``."""
    previous = np.concatenate([np.zeros_like(masks[:, :1]), masks[:, :-1]], axis=1)
    return (masks == 1) & (previous == 0)


def bill(masks: np.ndarray, prices: np.ndarray, power: PowerAssumptions) -> np.ndarray:
    """Window cost in USD per MW of training load, including idle power and restarts."""
    run, start = _coefficients(prices, power)
    return power.idle * prices.sum(axis=1) + (masks * run).sum(axis=1) + (_starts(masks) * start).sum(axis=1)


def one_block_masks(prices: np.ndarray, required_hours: int, power: PowerAssumptions) -> np.ndarray:
    """Cheapest unbroken block in every window. Ties resolve to the earliest start."""
    run, start = _coefficients(prices, power)
    begins = range(prices.shape[1] - required_hours + 1)
    totals = np.stack([run[:, b : b + required_hours].sum(axis=1) + start[:, b] for b in begins], axis=1)
    best = totals.argmin(axis=1)[:, None]
    hours = np.arange(prices.shape[1])[None, :]
    return ((hours >= best) & (hours < best + required_hours)).astype(np.int8)


def count_pauses(mask: Sequence[int]) -> int:
    """Number of times a started job stops and later resumes."""
    return max(len(find_starts(mask)) - 1, 0)


@dataclass(frozen=True)
class Replay:
    """Cost (USD per MW of load) and pauses for every submission and policy."""

    job_hours: int
    local_times: list[datetime]
    costs: dict[str, np.ndarray]
    pauses: np.ndarray


def replay(windows: Windows, job_hours: int, power: PowerAssumptions = DEFAULT_POWER) -> Replay:
    """Submit one job in every window and bill each policy at the actual prices."""
    if not 1 <= job_hours <= HORIZON:
        raise ValueError(f"Job length must fall between 1 and {HORIZON} hours.")
    seen, actual = windows.seen, windows.actual
    run_now = np.zeros(actual.shape, dtype=np.int8)
    run_now[:, :job_hours] = 1
    masks = {
        "run_now": run_now,
        "one_block": one_block_masks(seen, job_hours, power),
        "voltedge": solve_dynamic_program(*_coefficients(seen, power), job_hours, HORIZON),
        "perfect_foresight": solve_dynamic_program(*_coefficients(actual, power), job_hours, HORIZON),
    }
    return Replay(
        job_hours=job_hours,
        local_times=windows.local_times,
        costs={policy: bill(mask, actual, power) for policy, mask in masks.items()},
        pauses=np.maximum(_starts(masks["voltedge"]).sum(axis=1) - 1, 0),
    )


def savings_pct(baseline: np.ndarray, cost: np.ndarray) -> float | None:
    """Savings on the total bill. None when the baseline bill is not positive.

    Averaging per-job percentages is misleading here, because prices near or
    below zero make individual percentages explode.
    """
    total = float(baseline.sum())
    if total <= 0:
        return None
    return round(100.0 * (total - float(cost.sum())) / total, 2)


def _group(replayed: Replay, key: Callable[[datetime], str]) -> dict[str, dict[str, float | None]]:
    labels = np.array([key(moment) for moment in replayed.local_times])
    result = {}
    for label in sorted(set(labels.tolist())):
        chosen = labels == label
        base = replayed.costs["run_now"][chosen]
        result[label] = {
            policy: savings_pct(base, replayed.costs[policy][chosen]) for policy in POLICIES[1:]
        }
    return result


def is_workday_hour(moment: datetime) -> bool:
    """Monday to Friday, 09:00 to 16:59 local time. Public holidays are not excluded."""
    return moment.weekday() < 5 and 9 <= moment.hour < 17


def _monthly_costs(replayed: Replay) -> dict[str, dict[str, float]]:
    labels = np.array([f"{moment:%Y-%m}" for moment in replayed.local_times])
    return {
        month: {p: round(float(replayed.costs[p][labels == month].mean()), 2) for p in POLICIES}
        for month in sorted(set(labels.tolist()))
    }


def summarize(replayed: Replay) -> dict:
    """Aggregate one job length into the numbers reported in the docs."""
    base = replayed.costs["run_now"]
    jobs = len(base)
    # Market-year labels follow the window, for example 2023-12 to 2024-11.
    first = replayed.local_times[0]

    def market_year(moment: datetime) -> str:
        offset = ((moment.year - first.year) * 12 + moment.month - first.month) // 12
        begin = (first.year + offset, first.month)
        finish = divmod(begin[0] * 12 + begin[1] - 1 + 11, 12)
        return f"{begin[0]}-{begin[1]:02d} to {finish[0]}-{finish[1] + 1:02d}"

    return {
        "job_hours": replayed.job_hours,
        "jobs": jobs,
        "mean_cost_usd_per_mw": {p: round(float(replayed.costs[p].mean()), 2) for p in POLICIES},
        "savings_pct": {p: savings_pct(base, replayed.costs[p]) for p in POLICIES[1:]},
        "jobs_costlier_than_run_now_pct": {
            p: round(100.0 * float((replayed.costs[p] > base + 1e-9).mean()), 2) for p in POLICIES[1:]
        },
        "mean_pauses": round(float(replayed.pauses.mean()), 3),
        "mean_savings_usd_per_mw": round(float((base - replayed.costs["voltedge"]).mean()), 2),
        "by_year": _group(replayed, market_year),
        "by_month": _group(replayed, lambda moment: f"{moment:%Y-%m}"),
        "monthly_mean_cost_usd_per_mw": _monthly_costs(replayed),
        "workday": _group(replayed, lambda moment: "workday" if is_workday_hour(moment) else "other")["workday"],
        "by_submission_hour": _group(replayed, lambda moment: f"{moment.hour:02d}"),
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}%"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(row) + " |" for row in rows),
        "",
    ]


def render_markdown(report: dict) -> str:
    """Render the result tables. Generated, so the docs never drift from the data."""
    results = report["results"]
    job = report["chart_job_hours"]
    lines = [
        "# Backtest results",
        "",
        "Generated by `python backtest.py run`. Do not edit by hand. "
        "See [the method](../backtest.md) for definitions and limits.",
        "",
        f"* Prices: CAISO day-ahead hourly LMP at `{report['node']}`, {report['price_hours']:,} hours.",
        f"* Window: {report['start']} up to, but not including, {report['end']}.",
        f"* Price range: ${report['price_min']:,.2f} to ${report['price_max']:,.2f} per MWh, "
        f"mean ${report['price_mean']:,.2f}. {report['negative_hours_pct']:.1f}% of hours were below zero.",
        f"* Power assumptions, unless stated otherwise: {DEFAULT_POWER.label}.",
        "* Costs and savings cover the whole 24-hour window, including idle power.",
        "",
        "## Savings against starting immediately",
        "",
    ]
    lines += _table(
        ["Job length", "Jobs", "One block", "VoltEdge", "Perfect foresight", "VoltEdge, workday jobs",
         "VoltEdge cost more than starting now"],
        [
            [f"{r['job_hours']} h", f"{r['jobs']:,}", *(_pct(r["savings_pct"][p]) for p in POLICIES[1:]),
             _pct(r["workday"]["voltedge"]), f"{_pct(r['jobs_costlier_than_run_now_pct']['voltedge'])} of jobs"]
            for r in results
        ],
    )
    lines += [
        "Workday jobs are submitted Monday to Friday from 09:00 to 16:59 Pacific.",
        "",
        "## How the power assumptions change the result",
        "",
        f"A {job}-hour job. Percentages are shares of training power. The first row counts only the "
        "energy of the running job, which is how many simple estimates work.",
        "",
    ]
    lines += _table(
        ["Assumption", "One block", "VoltEdge", "VoltEdge, workday jobs", "Saved per job per MW", "Pauses per job"],
        [
            [item["label"], _pct(item["savings_pct"]["one_block"]), _pct(item["savings_pct"]["voltedge"]),
             _pct(item["workday_savings_pct"]), f"${item['mean_savings_usd_per_mw']:,.2f}", f"{item['mean_pauses']:.2f}"]
            for item in report["scenarios"]
        ],
    )
    lines += [
        "## Scaled to real clusters",
        "",
        f"Average for a {job}-hour job at the default assumptions. Dollars scale linearly with load, so "
        "percentages are the same for every row. The rows do not deliver the same amount of computing.",
        "",
    ]
    lines += _table(
        ["Cluster", "GPUs", "IT load", "PUE", "Meter load", "Window cost, start now", "Window cost, VoltEdge",
         "Saved per job"],
        [
            [item["cluster"], f"{item['gpu_count']}", f"{item['it_kw']:,.1f} kW", f"{item['pue']:.2f}",
             f"{item['meter_kw']:,.1f} kW", f"${item['run_now_usd']:,.2f}", f"${item['voltedge_usd']:,.2f}",
             f"${item['saved_usd']:,.2f}"]
            for item in report["clusters"]
        ],
    )
    hours = ("06", "09", "12", "18", "00")
    lines += ["## Savings depend on when the job is submitted", "", "VoltEdge, any day of the week.", ""]
    lines += _table(
        ["Job length", *(f"{hour}:00" for hour in hours)],
        [[f"{r['job_hours']} h", *(_pct(r["by_submission_hour"][hour]["voltedge"]) for hour in hours)] for r in results],
    )
    lines += ["## Average window cost per MW", ""]
    lines += _table(
        ["Job length", "Start now", "One block", "VoltEdge", "Pauses per job"],
        [
            [f"{r['job_hours']} h", *(f"${r['mean_cost_usd_per_mw'][p]:,.2f}" for p in POLICIES[:3]),
             f"{r['mean_pauses']:.2f}"]
            for r in results
        ],
    )
    lines += [
        "## If CAISO publishes late",
        "",
        f"The main results assume prices arrive by {PUBLICATION_HOUR}:00 Pacific. This stress test delays "
        f"every day to {LATE_PUBLICATION_HOUR}:00.",
        "",
    ]
    lines += _table(
        ["Job length", "VoltEdge, on time", "VoltEdge, always late"],
        [
            [f"{r['job_hours']} h", _pct(r["savings_pct"]["voltedge"]), _pct(r["late_publication_savings_pct"])]
            for r in results
        ],
    )
    years = list(results[0]["by_year"])
    lines += ["## VoltEdge savings by year", ""]
    lines += _table(
        ["Job length", *years],
        [[f"{r['job_hours']} h", *(_pct(r["by_year"][year]["voltedge"]) for year in years)] for r in results],
    )
    return "\n".join(lines).rstrip() + "\n"


def draw_monthly_chart(result: dict, path: Path) -> None:
    """Plot the average job cost per month. Percentages exceed 100 when prices go negative."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monthly = result["monthly_mean_cost_usd_per_mw"]
    months = list(monthly)
    figure, axis = plt.subplots(figsize=(10, 4.6), dpi=160, facecolor="#ffffff")
    axis.set_facecolor("#ffffff")
    for policy, label, color, dash in (
        ("run_now", "Start immediately", "#f47230", "--"),
        ("voltedge", "VoltEdge", "#257de0", "-"),
    ):
        values = [monthly[month][policy] for month in months]
        axis.plot(range(len(months)), values, dash, color=color, lw=2, label=label)
    ticks = range(0, len(months), 3)
    axis.set_xticks(list(ticks), [datetime.strptime(months[i], "%Y-%m").strftime("%b\n%Y") for i in ticks])
    axis.axhline(0, color="#8a8984", lw=1)
    axis.set_ylabel("Average window cost (USD per MW)", color="#666666")
    axis.set_title(
        f"Wholesale electricity cost of a {result['job_hours']}-hour job and idle power over 24 hours",
        loc="left", color="#191919", fontsize=12, pad=34,
    )
    axis.grid(axis="y", color="#efefef", lw=0.8)
    axis.tick_params(colors="#666666", length=0)
    axis.spines[:].set_visible(False)
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, frameon=False, borderaxespad=0.3)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


def build_report(
    times: Sequence[datetime], prices: np.ndarray, job_hours: Sequence[int], start: date, end: date, node: str
) -> dict:
    windows = build_windows(times, prices)
    late_windows = build_windows(times, prices, LATE_PUBLICATION_HOUR)
    results = []
    for hours in job_hours:
        item = summarize(replay(windows, hours))
        late = replay(late_windows, hours)
        item["late_publication_savings_pct"] = savings_pct(late.costs["run_now"], late.costs["voltedge"])
        results.append(item)

    chart_job = CHART_JOB_HOURS if CHART_JOB_HOURS in job_hours else job_hours[0]
    chart_result = next(item for item in results if item["job_hours"] == chart_job)
    scenarios = []
    for power in SCENARIOS:
        item = summarize(replay(windows, chart_job, power))
        scenarios.append(
            {
                "key": power.key,
                "label": power.label,
                "savings_pct": item["savings_pct"],
                "workday_savings_pct": item["workday"]["voltedge"],
                "mean_savings_usd_per_mw": item["mean_savings_usd_per_mw"],
                "mean_pauses": item["mean_pauses"],
            }
        )

    clusters = []
    per_mw = chart_result["mean_cost_usd_per_mw"]
    for code, units in EXAMPLE_CLUSTERS:
        cluster = build_cluster(code, units)
        megawatts = cluster.meter_kw / 1000.0
        clusters.append(
            {
                "cluster": f"{units} {HARDWARE[code].unit}s, {cluster.name}",
                "gpu_count": cluster.gpu_count,
                "it_kw": round(cluster.it_kw, 1),
                "pue": cluster.pue,
                "meter_kw": round(cluster.meter_kw, 2),
                "run_now_usd": round(per_mw["run_now"] * megawatts, 2),
                "voltedge_usd": round(per_mw["voltedge"] * megawatts, 2),
                "saved_usd": round(chart_result["mean_savings_usd_per_mw"] * megawatts, 2),
            }
        )
    return {
        "node": node,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "price_hours": len(prices),
        "price_mean": round(float(prices.mean()), 2),
        "price_min": round(float(prices.min()), 2),
        "price_max": round(float(prices.max()), 2),
        "negative_hours_pct": round(100.0 * float((prices < 0).mean()), 2),
        "chart_job_hours": chart_job,
        "results": results,
        "scenarios": scenarios,
        "clusters": clusters,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Backtest VoltEdge on historical CAISO prices.")
    parser.add_argument("command", choices=("download", "run"))
    parser.add_argument("--start", type=date.fromisoformat, default=DEFAULT_START, help="First month, YYYY-MM-01.")
    parser.add_argument("--end", type=date.fromisoformat, default=DEFAULT_END, help="Month after the last, YYYY-MM-01.")
    parser.add_argument("--node", default=DEFAULT_CAISO_NODE)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--job-hours", type=int, nargs="+", default=list(DEFAULT_JOB_HOURS))
    args = parser.parse_args(argv)

    if args.command == "download":
        download_history(args.start, args.end, args.data_dir, args.node)
        return
    times, prices = load_history(args.start, args.end, args.data_dir, args.node)
    report = build_report(times, prices, args.job_hours, args.start, args.end, args.node)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown = render_markdown(report)
    (args.output_dir / "results.md").write_text(markdown, encoding="utf-8")
    chart_job = next(item for item in report["results"] if item["job_hours"] == report["chart_job_hours"])
    draw_monthly_chart(chart_job, args.output_dir / "monthly_cost.png")
    print(markdown)


if __name__ == "__main__":
    main()
