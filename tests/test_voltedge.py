"""Tests for the solver, the grid simulation, the database fallback, and the API."""

from __future__ import annotations

import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import database  # noqa: E402
import solver  # noqa: E402
from grid_client import GridClient, RawGridPoint, SimulatedGridProvider, UnknownRegionError  # noqa: E402


@pytest.fixture()
def api_client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_KEY", raising=False)
    monkeypatch.setenv("VOLTEDGE_SQLITE_PATH", str(tmp_path / "test.db"))
    database.reset_database()
    import main

    # Keep the tests offline even when the developer's .env enables live data.
    monkeypatch.setattr(main, "grid_client", GridClient())
    yield TestClient(main.app)
    database.reset_database()


def test_solver_picks_cheapest_hours():
    prices = [50.0] * 24
    for hour in (3, 7, 11, 20):
        prices[hour] = 10.0
    carbon = [300.0] * 24
    result = solver.optimize_schedule(prices, carbon, required_hours=4, power_kw=1000.0)
    assert [hour for hour, flag in enumerate(result.mask) if flag] == [3, 7, 11, 20]
    assert result.solver_status == "optimal"
    assert result.optimized.cost_usd == pytest.approx(40.0)
    assert result.baseline.cost_usd == pytest.approx(160.0)
    assert result.cost_savings_pct == pytest.approx(75.0)


def test_solver_picks_the_cheapest_hours_when_pausing_is_free():
    forecast = GridClient().get_forecast("ERCOT")
    for required in range(1, 25):
        result = solver.optimize_schedule(forecast.prices, forecast.carbon, required, 750.0)
        expected = sum(sorted(forecast.prices)[:required]) * 0.75
        assert sum(result.mask) == required
        assert set(result.mask) <= {0, 1}
        assert result.optimized.cost_usd == pytest.approx(expected)
        assert result.optimized.cost_usd <= result.baseline.cost_usd + 1e-9


def test_solver_respects_deadline():
    prices = [100.0] * 12 + [1.0] * 12
    result = solver.optimize_schedule(prices, [200.0] * 24, 5, 100.0, deadline_hours=12)
    assert sum(result.mask[:12]) == 5
    assert sum(result.mask[12:]) == 0


def test_solver_carbon_price_shifts_schedule():
    prices = [20.0, 21.0] + [90.0] * 22
    carbon = [900.0, 100.0] + [500.0] * 22
    cost_only = solver.optimize_schedule(prices, carbon, 1, 1000.0)
    carbon_aware = solver.optimize_schedule(prices, carbon, 1, 1000.0, carbon_price_usd_per_tonne=100.0)
    assert cost_only.mask[0] == 1
    assert carbon_aware.mask[1] == 1


def test_solver_rejects_infeasible_and_malformed_inputs():
    prices = [30.0] * 24
    carbon = [300.0] * 24
    with pytest.raises(solver.InfeasibleScheduleError):
        solver.optimize_schedule(prices, carbon, 25, 100.0)
    with pytest.raises(solver.InfeasibleScheduleError):
        solver.optimize_schedule(prices, carbon, 8, 100.0, deadline_hours=6)
    with pytest.raises(solver.ScheduleInputError):
        solver.optimize_schedule(prices, carbon, 0, 100.0)
    with pytest.raises(solver.ScheduleInputError):
        solver.optimize_schedule(prices, carbon, 4, -5.0)
    with pytest.raises(solver.ScheduleInputError):
        solver.optimize_schedule(prices, carbon[:-1], 4, 100.0)
    with pytest.raises(solver.ScheduleInputError):
        solver.optimize_schedule([float("nan")] * 24, carbon, 4, 100.0)


def test_solver_falls_back_to_the_dynamic_program_when_cbc_fails(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("solver binary missing")

    monkeypatch.setattr(solver, "_solve_milp", broken)
    prices = [float(hour) for hour in range(24, 0, -1)]
    result = solver.optimize_schedule(prices, [300.0] * 24, 3, 100.0)
    assert result.solver_status == "optimal_dynamic_program_fallback"
    assert result.mask[-3:] == [1, 1, 1]


# Averages by local hour, December 2023 through November 2026. Prices are CAISO day-ahead
# LMP at SP15. Carbon applies the live provider's emission factors to CAISO's published
# fuel mix, sampled every 15 days (74 days).
CAISO_MEAN_PRICE = [41.2, 39.8, 38.6, 38.2, 39.0, 41.8, 44.0, 32.6, 16.9, 11.4, 10.6, 10.3,
                    9.9, 9.7, 10.9, 17.0, 26.6, 37.4, 49.7, 54.5, 50.1, 47.6, 44.6, 42.4]
CAISO_MEAN_CARBON = [198, 198, 197, 197, 198, 200, 194, 143, 90, 73, 68, 67,
                     67, 68, 73, 88, 118, 146, 173, 197, 202, 203, 203, 204]


def test_caiso_simulation_matches_the_average_real_day():
    start = datetime(2026, 7, 15, 7, 0, tzinfo=timezone.utc)  # local midnight in CAISO
    forecast = GridClient(SimulatedGridProvider(price_noise=0.0, carbon_noise=0.0)).get_forecast("CAISO", start=start)
    assert [point.hour_of_day for point in forecast.points] == list(range(24))

    def rmse(simulated, real):
        return (sum((a - b) ** 2 for a, b in zip(simulated, real)) / 24) ** 0.5

    assert rmse(forecast.prices, CAISO_MEAN_PRICE) < 3.0
    assert rmse(forecast.carbon, CAISO_MEAN_CARBON) < 10.0


def test_restart_cost_stops_the_solver_from_thrashing():
    # Alternating prices that differ by $1/MWh.
    prices = [30.0, 31.0] * 12
    carbon = [300.0] * 24
    free = solver.optimize_schedule(prices, carbon, 6, 1000.0)
    charged = solver.optimize_schedule(
        prices, carbon, 6, 1000.0, idle_kw=230.0, restart_kw=330.0, restart_minutes=17.0
    )
    assert free.optimized.starts == 6
    assert charged.optimized.starts == 1

    # A large price gap is still worth a pause.
    prices = [10.0] * 3 + [200.0] * 18 + [10.0] * 3
    split = solver.optimize_schedule(prices, carbon, 6, 1000.0, idle_kw=230.0, restart_kw=330.0, restart_minutes=17.0)
    assert split.optimized.starts == 2


def test_negative_prices_do_not_reward_needless_restarts():
    # Every hour pays the same, so extra starts would only burn energy.
    result = solver.optimize_schedule(
        [-50.0] * 24, [300.0] * 24, 6, 1000.0, idle_kw=230.0, restart_kw=1000.0, restart_minutes=31.0
    )
    assert result.optimized.restart_cost_usd == 0.0
    more_expensive = solver.optimize_schedule(
        [-5.0, 5.0] * 12, [300.0] * 24, 6, 1000.0, idle_kw=230.0, restart_kw=1000.0, restart_minutes=60.0
    )
    free = solver.optimize_schedule([-5.0, 5.0] * 12, [300.0] * 24, 6, 1000.0, idle_kw=230.0)
    assert more_expensive.optimized.starts <= free.optimized.starts
    assert more_expensive.optimized.cost_usd >= free.optimized.cost_usd


def test_idle_and_restart_costs_by_hand():
    prices = [100.0, 50.0, 10.0, 20.0]
    result = solver.evaluate_schedule(
        [0, 0, 1, 1], prices, [100.0] * 4, 1000.0, idle_kw=200.0, restart_kw=500.0, restart_minutes=30.0
    )
    assert result.idle_cost_usd == pytest.approx(0.2 * 150.0)
    assert result.restart_cost_usd == pytest.approx(0.3 * 0.5 * 50.0)  # billed in the hour before the start
    assert result.cost_usd == pytest.approx(30.0 + 7.5 + 30.0)
    assert result.energy_kwh == pytest.approx(2000.0 + 400.0 + 150.0)
    assert result.carbon_kg == pytest.approx(255.0)


def test_solver_rejects_impossible_power_levels():
    series = [30.0] * 24
    for levels in (
        {"idle_kw": -1.0},
        {"idle_kw": 101.0},
        {"idle_kw": 50.0, "restart_kw": 40.0, "restart_minutes": 5.0},
        {"restart_kw": 101.0, "restart_minutes": 5.0},
        {"restart_kw": 50.0, "restart_minutes": 90.0},
        {"idle_kw": float("nan")},
    ):
        with pytest.raises(solver.ScheduleInputError):
            solver.optimize_schedule(series, series, 4, 100.0, **levels)


def test_cluster_power_scales_with_units():
    import hardware

    cluster = hardware.build_cluster("H100", 32)
    assert (cluster.gpu_count, cluster.it_kw) == (256, pytest.approx(326.4))
    assert cluster.meter_kw == pytest.approx(440.64)
    assert hardware.build_cluster("h100", 64).meter_kw == pytest.approx(2 * cluster.meter_kw)
    assert hardware.build_cluster("GB200_NVL72", 2, pue=1.1).meter_kw == pytest.approx(264.0)
    for arguments in (("TPU", 1), ("H100", 0), ("H100", 1, 0.9)):
        with pytest.raises(hardware.HardwareError):
            hardware.build_cluster(*arguments)


def test_simulated_cheap_hours_are_midday_in_caiso_and_overnight_elsewhere():
    for region, offset, cheap, peak in (
        ("CAISO", 7, range(8, 16), range(18, 21)),
        ("ERCOT", 5, range(0, 7), range(16, 21)),
        ("PJM", 4, range(0, 7), range(16, 21)),
        ("NYISO", 4, range(0, 7), range(16, 21)),
    ):
        start = datetime(2026, 7, 15, offset, 0, tzinfo=timezone.utc)  # local midnight
        points = GridClient().get_forecast(region, start=start).points
        ranked = sorted(points, key=lambda point: point.price_usd_mwh)
        assert ranked[0].hour_of_day in cheap
        assert ranked[-1].hour_of_day in peak
        assert ranked[-1].is_stressed
        assert GridClient().get_forecast(region, start=start).prices == [point.price_usd_mwh for point in points]


def test_grid_client_falls_back_when_live_provider_fails():
    class BrokenProvider:
        source_name = "live"

        def fetch(self, profile, start, hours) -> list[RawGridPoint]:
            raise ConnectionError("upstream down")

    forecast = GridClient(provider=BrokenProvider()).get_forecast("PJM")
    assert forecast.source == "simulation"
    assert len(forecast.points) == 24
    with pytest.raises(UnknownRegionError):
        GridClient().get_forecast("ATLANTIS")


def test_stressed_hours_are_the_top_ranked_hours(monkeypatch):
    import grid_client

    scores = [0.1, 0.9, 0.9, 0.0, 0.5, 0.7, 0.3, 0.2]
    assert grid_client.flag_stressed_hours(scores, 3) == [False, True, True, False, False, True, False, False]
    assert grid_client.flag_stressed_hours([0.0] * 24, 5) == [False] * 24

    monkeypatch.delenv("VOLTEDGE_STRESSED_HOURS", raising=False)
    assert grid_client.stressed_hour_count() == 5
    for raw, expected in (("4", 4), ("6", 6), ("12", 6), ("1", 4), ("many", 5)):
        monkeypatch.setenv("VOLTEDGE_STRESSED_HOURS", raw)
        assert grid_client.stressed_hour_count() == expected
    monkeypatch.setenv("VOLTEDGE_STRESSED_HOURS", "4")
    assert sum(GridClient().get_forecast("CAISO").stressed) == 4


def _live_provider(prices, fuel_mix):
    import live_provider

    return live_provider.CaisoLiveProvider(
        eia_api_key="test-key",
        price_fetcher=lambda start, end: prices,
        fuel_mix_fetcher=lambda: fuel_mix,
    )


def test_carbon_intensity_from_fuel_mix():
    import live_provider

    mix = {"NG": 500.0, "SUN": 400.0, "NUC": 100.0, "OTH": 900.0, "WND": -20.0}
    expected = 500.0 * live_provider.EMISSION_FACTORS_G_PER_KWH["NG"] / 1000.0
    assert live_provider.carbon_intensity_from_mix(mix) == pytest.approx(expected)
    assert live_provider.carbon_intensity_from_mix({"OTH": 100.0}) is None
    assert live_provider.carbon_intensity_from_mix({}) is None


def test_live_provider_marks_estimated_hours():
    start = datetime(2026, 11, 15, 23, 0, tzinfo=timezone.utc)
    # Prices are published for the first 9 hours of the window plus the whole previous day.
    prices = {start + timedelta(hours=offset): 40.0 + offset for offset in range(-24, 9)}
    # Fuel mix data ends 16 hours before the window starts.
    fuel_mix = {
        start + timedelta(hours=offset): {"NG": 100.0, "SUN": 100.0} for offset in range(-48, -16)
    }
    forecast = GridClient(provider=_live_provider(prices, fuel_mix)).get_forecast("CAISO", start=start)

    assert forecast.source.startswith("live")
    assert forecast.notice is None
    assert [point.price_estimated for point in forecast.points] == [False] * 9 + [True] * 15
    assert forecast.points[0].price_usd_mwh == 40.0
    # Hour 9 reuses the same hour of the previous day: offset 9 - 24 = -15.
    assert forecast.points[9].price_usd_mwh == 25.0
    assert all(point.carbon_estimated for point in forecast.points)
    assert all(point.carbon_g_kwh == 220.0 for point in forecast.points)


def test_live_provider_failures_fall_back_to_simulation():
    import live_provider

    start = datetime(2026, 11, 15, 23, 0, tzinfo=timezone.utc)
    stale_prices = {start - timedelta(days=30): 40.0}
    fuel_mix = {start - timedelta(hours=20): {"NG": 100.0}}
    forecast = GridClient(provider=_live_provider(stale_prices, fuel_mix)).get_forecast("CAISO", start=start)
    assert forecast.source == "simulation"
    assert "Live grid data is unavailable" in forecast.notice

    other_region = GridClient(provider=_live_provider({}, {})).get_forecast("ERCOT", start=start)
    assert other_region.source == "simulation"
    assert "CAISO only" in other_region.notice

    with pytest.raises(live_provider.LiveDataError):
        live_provider.CaisoLiveProvider(eia_api_key="")


def test_database_falls_back_to_sqlite(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://invalid.invalid")
    monkeypatch.setenv("SUPABASE_KEY", "not-a-real-key")
    monkeypatch.setenv("VOLTEDGE_SQLITE_PATH", str(tmp_path / "fallback.db"))
    db = database.build_database()
    assert db.backend_name == "sqlite"
    assert db.ping()

    row = {
        "region": "CAISO",
        "ts": "2026-01-01T00:00:00+00:00",
        "price_usd_mwh": 40.0,
        "carbon_g_kwh": 250.0,
        "stress_score": 0.2,
        "is_stressed": False,
        "price_estimated": False,
        "carbon_estimated": True,
        "source": "simulation",
    }
    assert db.upsert_grid_logs([row]) == 1
    assert db.upsert_grid_logs([{**row, "price_usd_mwh": 45.0}]) == 1
    logs = db.fetch_grid_logs("CAISO")
    assert len(logs) == 1
    assert logs[0]["price_usd_mwh"] == 45.0

    monkeypatch.setenv("VOLTEDGE_SQLITE_PATH", str(tmp_path / "missing_dir" / "x.db"))
    monkeypatch.delenv("SUPABASE_URL")
    assert database.build_database().backend_name == "sqlite-memory"


def test_api_end_to_end(api_client):
    health = api_client.get("/health")
    assert health.status_code == 200
    assert health.json()["storage_backend"] == "sqlite"

    grid = api_client.get("/grid/metrics", params={"region": "caiso"})
    assert grid.status_code == 200
    body = grid.json()
    assert len(body["forecast"]) == 24
    assert body["current"] == body["forecast"][0]
    assert body["persisted"] is True

    response = api_client.post("/schedule/optimize", json={"required_hours": 6, "power_kw": 500})
    assert response.status_code == 200
    schedule = response.json()
    assert len(schedule["execution_mask"]) == 24
    assert sum(schedule["execution_mask"]) == 6
    assert schedule["persisted"] is True
    assert [hour["price_usd_mwh"] for hour in schedule["hours"]] == [
        hour["price_usd_mwh"] for hour in body["forecast"]
    ]

    history = api_client.get("/schedule/history").json()
    assert history["count"] == 1
    assert history["schedules"][0]["execution_mask"] == schedule["execution_mask"]


def test_api_rejects_bad_requests(api_client):
    too_long = api_client.post("/schedule/optimize", json={"required_hours": 30, "power_kw": 500})
    assert too_long.status_code == 422
    assert "30 compute hours" in too_long.json()["detail"]

    past_deadline = api_client.post(
        "/schedule/optimize", json={"required_hours": 8, "power_kw": 500, "deadline_hours": 4}
    )
    assert past_deadline.status_code == 422

    assert api_client.post("/schedule/optimize", json={"required_hours": 0, "power_kw": 500}).status_code == 422
    assert api_client.post("/schedule/optimize", json={"required_hours": 4, "power_kw": -1}).status_code == 422
    for bad in (
        {"hardware": "TPU"},
        {"units": 0},
        {"pue": 0.9},
        {"power_kw": 100, "hardware": "H100"},
        {"idle_power_pct": 40, "restart_power_pct": 33},
        {"restart_minutes": 61},
    ):
        assert api_client.post("/schedule/optimize", json={"required_hours": 4, **bad}).status_code == 422
    assert (
        api_client.post(
            "/schedule/optimize", json={"required_hours": 4, "power_kw": 100, "region": "ATLANTIS"}
        ).status_code
        == 404
    )
    assert api_client.get("/grid/metrics", params={"region": "ATLANTIS"}).status_code == 404


def test_api_defaults_to_a_256_gpu_cluster_with_real_overheads(api_client):
    assert {item["code"] for item in api_client.get("/hardware").json()} == {"H100", "H200", "B200", "GB200_NVL72", "GB300_NVL72"}
    body = api_client.post("/schedule/optimize", json={"required_hours": 6}).json()
    cluster, metrics = body["cluster"], body["metrics"]
    assert cluster["gpu_count"] == 256
    assert body["power_kw"] == pytest.approx(440.64)
    assert cluster["idle_kw"] == pytest.approx(440.64 * 0.23)
    assert metrics["optimized_idle_cost_usd"] > 0
    assert metrics["optimized_restart_cost_usd"] > 0
    assert metrics["optimized_cost_usd"] <= metrics["baseline_cost_usd"]
    stored = api_client.get("/schedule/history").json()["schedules"][0]
    assert (stored["hardware"], stored["gpu_count"], stored["idle_power_pct"]) == ("H100", 256, 23.0)

    doubled = api_client.post("/schedule/optimize", json={"required_hours": 6, "units": 64}).json()
    assert doubled["metrics"]["cost_savings_usd"] == pytest.approx(2 * metrics["cost_savings_usd"], abs=0.02)
    assert doubled["metrics"]["cost_savings_pct"] == metrics["cost_savings_pct"]


def test_old_sqlite_databases_gain_the_new_columns(tmp_path):
    import sqlite3

    path = str(tmp_path / "old.db")
    database.SQLiteDatabase(path)
    connection = sqlite3.connect(path)
    for column in database.ADDED_COLUMNS["schedules"]:
        connection.execute(f"ALTER TABLE schedules DROP COLUMN {column}")
    connection.commit()
    connection.close()
    record = {column: 1 for column in database.SCHEDULE_COLUMNS}
    record.update(region="CAISO", horizon_start="x", solver_status="optimal", data_source="simulation",
                  execution_mask=[1, 0], baseline_mask=[1, 0], hardware=None, gpu_count=None, pue=None)
    stored = database.SQLiteDatabase(path).insert_schedule(record)
    assert stored["execution_mask"] == [1, 0]
    assert stored["hardware"] is None


def test_submission_hour_moves_the_window(api_client):
    from datetime import datetime, timezone

    import grid_client

    # 21:30 UTC is 13:30 in California.
    now = datetime(2026, 12, 29, 21, 30, tzinfo=timezone.utc)
    assert grid_client.next_local_hour("CAISO", 18, now).isoformat() == "2026-12-29T18:00:00-08:00"
    assert grid_client.next_local_hour("CAISO", 13, now).isoformat() == "2026-12-29T13:00:00-08:00"
    assert grid_client.next_local_hour("CAISO", 9, now).isoformat() == "2026-12-30T09:00:00-08:00"

    body = api_client.post("/schedule/optimize", json={"required_hours": 6, "submit_hour": 18}).json()
    assert body["hours"][0]["hour_of_day"] == 18
    assert api_client.post("/schedule/optimize", json={"required_hours": 6, "submit_hour": 24}).status_code == 422


def test_submission_hour_needs_simulated_data(api_client, monkeypatch):
    import main

    class Live:
        source_name = "live"

    monkeypatch.setattr(main.grid_client, "_provider", Live())
    response = api_client.post("/schedule/optimize", json={"required_hours": 6, "submit_hour": 18})
    assert response.status_code == 422
    assert "simulated" in response.json()["detail"]
