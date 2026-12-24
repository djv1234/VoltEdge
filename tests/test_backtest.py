"""Tests for the historical backtest. They use synthetic prices and no network."""

from __future__ import annotations

import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import backtest  # noqa: E402
import live_provider  # noqa: E402
import solver  # noqa: E402


def _history(start: date, end: date, seed: int = 7):
    first, last = backtest.market_midnight(start), backtest.market_midnight(end)
    times = backtest._expected_hours(first, last)
    return times, np.random.default_rng(seed).normal(35.0, 30.0, len(times)).round(2)


def _index(times, *local):
    return times.index(datetime(*local, tzinfo=backtest.MARKET_ZONE).astimezone(timezone.utc))


@pytest.mark.parametrize("hour, unpublished", [(0, 0), (9, 9), (12, 12), (13, 0), (20, 0)])
def test_scheduler_never_sees_unpublished_prices(hour, unpublished):
    times, prices = _history(date(2025, 6, 1), date(2025, 7, 1))
    index = _index(times, 2025, 6, 10, hour)
    seen = backtest.visible_prices(times, prices, index)
    known = 24 - unpublished
    assert np.array_equal(seen[:known], prices[index : index + known])
    assert np.array_equal(seen[known:], prices[index + known - 24 : index])

    late = backtest.visible_prices(times, prices, index, publication_hour=16)
    hidden = 24 - (hour if hour < 16 else 0)
    assert np.array_equal(late[:hidden], prices[index : index + hidden])
    assert np.array_equal(late[hidden:], prices[index + hidden - 24 : index])

    # Changing an unpublished price must not change what the scheduler sees.
    changed = prices.copy()
    changed[index + known : index + 24] += 1000.0
    assert np.array_equal(backtest.visible_prices(times, changed, index), seen)


@pytest.mark.parametrize("day", [date(2025, 3, 8), date(2025, 3, 9), date(2025, 11, 1), date(2025, 11, 2)])
def test_visible_prices_match_the_live_provider_across_clock_changes(day):
    times, prices = _history(date(2025, 3, 1), date(2025, 12, 1))
    for hour in (0, 4, 12, 13, 23):
        index = _index(times, day.year, day.month, day.day, hour)
        last_day = day + timedelta(days=1 if hour >= 13 else 0)
        published = {
            moment: price
            for moment, price in zip(times, prices.tolist())
            if moment.astimezone(backtest.MARKET_ZONE).date() <= last_day
        }
        expected = [live_provider.fill_by_hour_of_day(published, moment)[0] for moment in times[index : index + 24]]
        assert backtest.visible_prices(times, prices, index).tolist() == expected


def test_greedy_matches_the_mixed_integer_solver():
    times, prices = _history(date(2025, 6, 1), date(2025, 7, 1))
    for index in range(24, 600, 97):
        window = prices[index : index + 24].tolist()
        for hours in (4, 12):
            greedy = np.dot(solver.solve_greedy(window, hours, 24), window)
            milp = np.dot(solver._solve_milp(window, hours, 24), window)
            assert greedy == pytest.approx(milp)


def test_one_block_and_pause_count():
    prices = [9.0, 1.0, 9.0, 3.0, 3.0, 9.0]
    assert backtest.one_block_mask(prices, 2) == [0, 0, 0, 1, 1, 0]
    assert backtest.count_pauses([0, 1, 0, 1, 1, 0, 1]) == 2
    assert backtest.count_pauses([1, 1, 0, 0]) == 0
    assert backtest.count_pauses([0, 0]) == 0


def test_replay_orders_policies_and_accounts_for_every_job():
    times, prices = _history(date(2025, 6, 1), date(2025, 7, 1))
    result = backtest.replay(times, prices, 6)
    assert len(result.local_times) == len(prices) - 47
    assert result.costs["run_now"][0] == pytest.approx(prices[24:30].sum())
    for policy in backtest.POLICIES:
        assert (result.costs["perfect_foresight"] <= result.costs[policy] + 1e-9).all()
    # With every price published, free pausing can never lose to one block.
    published = np.array([13 <= moment.hour for moment in result.local_times])
    assert (result.costs["voltedge"][published] <= result.costs["one_block"][published] + 1e-9).all()


def test_savings_use_the_total_bill():
    # One near-zero job would turn an average of percentages into nonsense.
    assert backtest.savings_pct(np.array([100.0, 0.01]), np.array([80.0, -10.0])) == pytest.approx(30.01)
    assert backtest.savings_pct(np.array([-5.0, 1.0]), np.array([-6.0, 0.0])) is None


def test_workday_hours():
    zone = backtest.MARKET_ZONE
    assert backtest.is_workday_hour(datetime(2025, 6, 6, 9, tzinfo=zone))  # Friday
    assert not backtest.is_workday_hour(datetime(2025, 6, 6, 17, tzinfo=zone))
    assert not backtest.is_workday_hour(datetime(2025, 6, 7, 10, tzinfo=zone))  # Saturday


def test_download_resumes_and_rejects_gaps(tmp_path):
    times, prices = _history(date(2025, 3, 1), date(2025, 5, 1))
    history = dict(zip(times, prices.tolist()))
    calls = []

    def fetcher(node, start, end):
        calls.append(start)
        return {moment: price for moment, price in history.items() if start <= moment <= end}

    window = (date(2025, 3, 1), date(2025, 5, 1))
    backtest.download_history(*window, tmp_path, "NODE", fetcher)
    backtest.download_history(*window, tmp_path, "NODE", fetcher)
    assert len(calls) == 2
    loaded_times, loaded_prices = backtest.load_history(*window, tmp_path, "NODE")
    assert loaded_times == times
    assert loaded_prices.tolist() == prices.tolist()

    del history[times[100]]
    with pytest.raises(backtest.BacktestDataError, match="1 hours are missing"):
        backtest.download_history(*window, tmp_path / "gap", "NODE", fetcher)
    assert not list((tmp_path / "gap").rglob("*.csv"))


def test_run_writes_the_report(tmp_path):
    times, prices = _history(date(2024, 12, 1), date(2025, 2, 1))
    history = dict(zip(times, prices.tolist()))
    backtest.download_history(
        date(2024, 12, 1), date(2025, 2, 1), tmp_path / "data", "NODE", lambda node, start, end: history
    )
    backtest.main(
        ["run", "--start", "2024-12-01", "--end", "2025-02-01", "--node", "NODE", "--job-hours", "6",
         "--data-dir", str(tmp_path / "data"), "--output-dir", str(tmp_path / "out")]
    )
    assert "2024-12 to 2025-11" in (tmp_path / "out" / "results.md").read_text(encoding="utf-8")
    assert (tmp_path / "out" / "summary.json").exists()
    assert (tmp_path / "out" / "monthly_cost.png").stat().st_size > 0
