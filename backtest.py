"""Backtest the VoltEdge scheduler on historical CAISO day-ahead prices.

    python backtest.py download
    python backtest.py run

``download`` saves hourly prices, one CSV per month, and skips months that are
already complete. ``run`` replays one job submission for every hour in the
window and writes ``summary.json``, ``results.md``, and ``monthly_cost.png``.

Four policies are compared on the same job:

* ``run_now``: start immediately and never pause. This is the baseline.
* ``one_block``: wait for the cheapest unbroken block, never pause.
* ``voltedge``: choose the cheapest hours with free pausing, as the app does.
* ``perfect_foresight``: the same choice with every price known in advance.

``one_block`` and ``voltedge`` see only the prices CAISO had published at the
time of submission. Hours that were still unpublished reuse the price of the
same hour one day earlier, which is what ``live_provider.py`` does. Every policy
is then billed at the actual price.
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
from solver import build_baseline_mask, solve_greedy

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
POLICIES = ("run_now", "one_block", "voltedge", "perfect_foresight")

PriceFetcher = Callable[[str, datetime, datetime], dict[datetime, float]]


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


def one_block_mask(prices: Sequence[float], required_hours: int) -> list[int]:
    """Cheapest unbroken block. Ties resolve to the earliest start."""
    totals = [sum(prices[start : start + required_hours]) for start in range(len(prices) - required_hours + 1)]
    best = min(range(len(totals)), key=lambda start: (totals[start], start))
    return [1 if best <= hour < best + required_hours else 0 for hour in range(len(prices))]


def count_pauses(mask: Sequence[int]) -> int:
    """Number of times a started job stops and later resumes."""
    starts = sum(1 for hour, flag in enumerate(mask) if flag and (hour == 0 or not mask[hour - 1]))
    return max(starts - 1, 0)


@dataclass(frozen=True)
class Replay:
    """Cost (USD per MW of load) and pauses for every submission and policy."""

    job_hours: int
    local_times: list[datetime]
    costs: dict[str, np.ndarray]
    pauses: np.ndarray


def replay(
    times: Sequence[datetime], prices: np.ndarray, job_hours: int, publication_hour: int = PUBLICATION_HOUR
) -> Replay:
    """Submit one job at every hour that has a day of history and a full window ahead."""
    if not 1 <= job_hours <= HORIZON:
        raise ValueError(f"Job length must fall between 1 and {HORIZON} hours.")
    costs: dict[str, list[float]] = {policy: [] for policy in POLICIES}
    pauses, local_times = [], []
    for index in range(24, len(prices) - HORIZON + 1):
        actual = prices[index : index + HORIZON]
        seen = visible_prices(times, prices, index, publication_hour).tolist()
        masks = {
            "run_now": build_baseline_mask(job_hours, HORIZON),
            "one_block": one_block_mask(seen, job_hours),
            "voltedge": solve_greedy(seen, job_hours, HORIZON),
            "perfect_foresight": solve_greedy(actual.tolist(), job_hours, HORIZON),
        }
        for policy, mask in masks.items():
            costs[policy].append(float(np.dot(mask, actual)))
        pauses.append(count_pauses(masks["voltedge"]))
        local_times.append(times[index].astimezone(MARKET_ZONE))
    if not local_times:
        raise BacktestDataError("The price history is too short for a single submission.")
    return Replay(
        job_hours=job_hours,
        local_times=local_times,
        costs={policy: np.array(values) for policy, values in costs.items()},
        pauses=np.array(pauses),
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
    extra = float((replayed.costs["one_block"] - replayed.costs["voltedge"]).sum())
    total_pauses = int(replayed.pauses.sum())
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
        "mean_pauses": round(total_pauses / jobs, 3),
        # Above this cost per pause, free pausing loses to one unbroken block.
        "break_even_usd_per_mw_per_pause": round(extra / total_pauses, 2) if total_pauses else None,
        "by_year": _group(replayed, market_year),
        "by_month": _group(replayed, lambda moment: f"{moment:%Y-%m}"),
        "monthly_mean_cost_usd_per_mw": _monthly_costs(replayed),
        "workday": _group(replayed, lambda moment: "workday" if is_workday_hour(moment) else "other")["workday"],
        "by_submission_hour": _group(replayed, lambda moment: f"{moment.hour:02d}"),
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}%"


def render_markdown(report: dict) -> str:
    """Render the result tables. Generated, so the docs never drift from the data."""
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
        "",
        "## Savings against starting immediately",
        "",
        "| Job length | Jobs | One block | VoltEdge | Perfect foresight | VoltEdge cost more than starting now |",
        "|---|---|---|---|---|---|",
    ]
    for item in report["results"]:
        saved = item["savings_pct"]
        lines.append(
            f"| {item['job_hours']} h | {item['jobs']:,} | {_pct(saved['one_block'])} | {_pct(saved['voltedge'])} "
            f"| {_pct(saved['perfect_foresight'])} | {_pct(item['jobs_costlier_than_run_now_pct']['voltedge'])} of jobs |"
        )
    lines += [
        "",
        "## Savings depend on when the job is submitted",
        "",
        "The table above weights every hour of the day equally. This one shows VoltEdge for jobs "
        "submitted Monday to Friday from 09:00 to 16:59 Pacific, and for selected hours on any day.",
        "",
        "| Job length | Workday | 06:00 | 09:00 | 12:00 | 18:00 | 00:00 |",
        "|---|---|---|---|---|---|---|",
    ]
    for item in report["results"]:
        by_hour = item["by_submission_hour"]
        cells = " | ".join(_pct(by_hour[hour]["voltedge"]) for hour in ("06", "09", "12", "18", "00"))
        lines.append(f"| {item['job_hours']} h | {_pct(item['workday']['voltedge'])} | {cells} |")
    lines += [
        "",
        "## Cost and pauses",
        "",
        "Costs are average USD per job for each MW of load. The last column is the cost per "
        "pause at which free pausing stops beating one unbroken block, on average.",
        "",
        "| Job length | Start now | One block | VoltEdge | Pauses per job | Break-even cost per pause |",
        "|---|---|---|---|---|---|",
    ]
    for item in report["results"]:
        cost = item["mean_cost_usd_per_mw"]
        limit = item["break_even_usd_per_mw_per_pause"]
        lines.append(
            f"| {item['job_hours']} h | ${cost['run_now']:,.2f} | ${cost['one_block']:,.2f} | ${cost['voltedge']:,.2f} "
            f"| {item['mean_pauses']:.2f} | {'n/a' if limit is None else f'${limit:,.2f} per MW'} |"
        )
    lines += [
        "",
        "## If CAISO publishes late",
        "",
        f"The main results assume prices arrive by {PUBLICATION_HOUR}:00 Pacific. This stress test delays "
        f"every day to {LATE_PUBLICATION_HOUR}:00.",
        "",
        "| Job length | VoltEdge, on time | VoltEdge, always late |",
        "|---|---|---|",
    ]
    for item in report["results"]:
        lines.append(
            f"| {item['job_hours']} h | {_pct(item['savings_pct']['voltedge'])} "
            f"| {_pct(item['late_publication_savings_pct'])} |"
        )
    lines += ["", "## VoltEdge savings by year", ""]
    years = list(report["results"][0]["by_year"])
    lines += ["| Job length | " + " | ".join(years) + " |", "|---" * (len(years) + 1) + "|"]
    for item in report["results"]:
        cells = " | ".join(_pct(item["by_year"][year]["voltedge"]) for year in years)
        lines.append(f"| {item['job_hours']} h | {cells} |")
    return "\n".join(lines) + "\n"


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
    axis.set_ylabel("Average cost per job (USD per MW)", color="#666666")
    axis.set_title(
        f"Wholesale electricity cost of a {result['job_hours']}-hour job, CAISO day-ahead prices",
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
    results = []
    for hours in job_hours:
        item = summarize(replay(times, prices, hours))
        late = replay(times, prices, hours, LATE_PUBLICATION_HOUR)
        item["late_publication_savings_pct"] = savings_pct(late.costs["run_now"], late.costs["voltedge"])
        results.append(item)
    return {
        "node": node,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "price_hours": len(prices),
        "price_mean": round(float(prices.mean()), 2),
        "price_min": round(float(prices.min()), 2),
        "price_max": round(float(prices.max()), 2),
        "negative_hours_pct": round(100.0 * float((prices < 0).mean()), 2),
        "results": results,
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
    chart_job = next((item for item in report["results"] if item["job_hours"] == 6), report["results"][0])
    draw_monthly_chart(chart_job, args.output_dir / "monthly_cost.png")
    print(markdown)


if __name__ == "__main__":
    main()
