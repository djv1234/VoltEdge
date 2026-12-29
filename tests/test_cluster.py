"""Tests for the shared cluster scheduler."""

from __future__ import annotations

import itertools
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cluster_solver as cs  # noqa: E402
import hardware  # noqa: E402
from solver import ScheduleInputError, optimize_schedule  # noqa: E402

FULL = (cs.Mode("full", 1.0, 1.0),)
CAPS = cs.build_modes("H100", True)


def _spec(nodes=10, limit=1.0, modes=FULL, idle=0.23, restart=0.33, minutes=17.0):
    return cs.ClusterSpec(nodes, 100.0, limit * nodes * 100.0, idle, restart, minutes, modes)


def _plan(jobs, spec, prices, **kwargs):
    return cs.optimize_cluster(jobs, spec, prices, [0.0] * len(prices), **kwargs)


def _check(plan, jobs, spec):
    """Re-derive every constraint from the mode lists alone."""
    speed = {mode.name: mode.speed for mode in spec.modes}
    power = {mode.name: mode.power for mode in spec.modes}
    horizon = len(plan.load_kw)
    nodes, load = [0] * horizon, [spec.idle_share * spec.full_load_kw] * horizon
    for item, job in zip(plan.jobs, jobs):
        for hour, mode in enumerate(item.modes):
            if mode is None:
                continue
            assert hour < job.deadline_hours
            nodes[hour] += job.nodes
            load[hour] += (power[mode] - spec.idle_share) * job.nodes * spec.node_kw
            if hour > 0 and item.modes[hour - 1] is None and spec.restart_minutes > 0:
                nodes[hour - 1] += job.nodes
                load[hour - 1] += (spec.restart_share - spec.idle_share) * job.nodes * spec.node_kw
        used = [speed[mode] for mode in item.modes if mode is not None]
        assert item.unfinished_hours == pytest.approx(max(job.hours - sum(used), 0.0), abs=1e-6)
        # Every hour is needed, so negative prices cannot buy extra running time.
        if used:
            assert sum(used) - min(used) < job.hours
        if not job.flexible:
            assert item.modes == ["full"] * len(used) + [None] * (horizon - len(used))
    assert max(nodes) <= spec.nodes
    assert max(load) <= spec.power_limit_kw * (1 + 1e-6)
    assert plan.peak_kw == pytest.approx(max(load))
    assert max(plan.load_kw) <= plan.peak_kw + 1e-6


@pytest.mark.parametrize("limit", (0.5, 0.75, 1.0))
@pytest.mark.parametrize("modes", (FULL, CAPS), ids=("pausing", "capping"))
def test_example_mix_respects_every_limit(limit, modes):
    prices = np.random.default_rng(int(limit * 100)).normal(15.0, 30.0, 24).tolist()
    jobs = cs.example_jobs(512)
    spec = _spec(512, limit, modes)
    _check(_plan(jobs, spec, prices, seconds=1.0), jobs, spec)
    queue = cs.evaluate_plan(jobs, cs.baseline_modes(jobs, spec, 24), spec, prices, [0.0] * 24)
    _check(queue, jobs, spec)


@pytest.mark.parametrize("limit", (0.7, 1.0))
def test_small_cases_match_brute_force(limit):
    """Try every combination of modes for two jobs over five hours."""
    modes = (cs.Mode("full", 1.0, 1.0), cs.Mode("400 W", 0.6, 0.7))
    spec = _spec(4, limit, modes)
    jobs = [cs.Job("a", 2, 2, 5, "high"), cs.Job("b", 2, 2, 4, "low")]
    rng = np.random.default_rng(1)
    for _ in range(3):
        prices = rng.normal(10.0, 30.0, 5).tolist()
        best = None
        options = [
            [c for c in itertools.product((None, "full", "400 W"), repeat=5) if not any(c[job.deadline_hours:])]
            for job in jobs
        ]
        for chosen in itertools.product(*options):
            plan = cs.evaluate_plan(jobs, chosen, spec, prices, [0.0] * 5)
            try:
                _check(plan, jobs, spec)
            except AssertionError:
                continue
            missed = plan.unfinished_node_hours
            rank = (round(missed["high"], 3), round(missed["low"], 3), plan.cost_usd)
            best = rank if best is None or rank < best else best
        plan = _plan(jobs, spec, prices)
        assert plan.unfinished_node_hours["high"] == pytest.approx(best[0], abs=2e-3)
        assert plan.unfinished_node_hours["low"] == pytest.approx(best[1], abs=2e-3)
        assert best[2] - 1e-6 <= plan.cost_usd <= best[2] + 0.01 * abs(best[2]) + 1e-3


def test_one_job_matches_the_single_job_solver():
    prices = np.random.default_rng(2).normal(15.0, 30.0, 24).tolist()
    job = cs.Job("only", 10, 7)
    plan = _plan([job], _spec(), prices)
    single = optimize_schedule(prices, [0.0] * 24, 7, 1000.0, idle_kw=230.0, restart_kw=330.0, restart_minutes=17.0)
    assert plan.cost_usd == pytest.approx(single.optimized.cost_usd, rel=0.006)
    assert plan.cost_usd >= single.optimized.cost_usd - 1e-6


def test_strict_priorities_decide_who_gives_way():
    # Only one of the two jobs fits, and the low-priority job is larger.
    jobs = [cs.Job("low", 6, 4, 4, "low"), cs.Job("high", 5, 4, 4, "high")]
    plan = _plan(jobs, _spec(), [10.0] * 24)
    assert plan.unfinished_node_hours == {"high": 0.0, "medium": 0.0, "low": 24.0}
    swapped = [replace(jobs[0], priority="high"), replace(jobs[1], priority="low")]
    assert _plan(swapped, _spec(), [10.0] * 24).unfinished_node_hours["high"] == 0.0


def test_capping_finishes_more_work_under_a_tight_limit():
    jobs = [cs.Job("a", 5, 6, 6), cs.Job("b", 5, 6, 6)]
    plain = _plan(jobs, _spec(limit=0.8), [10.0] * 24)
    capped = _plan(jobs, _spec(limit=0.8, modes=CAPS), [10.0] * 24)
    assert sum(capped.unfinished_node_hours.values()) < sum(plain.unfinished_node_hours.values())


def test_negative_prices_never_extend_a_job():
    plan = _plan([cs.Job("a", 5, 3)], _spec(modes=CAPS), [-40.0] * 24)
    used = [mode for mode in plan.jobs[0].modes if mode is not None]
    speed = {mode.name: mode.speed for mode in CAPS}
    assert sum(speed[mode] for mode in used) - min(speed[mode] for mode in used) < 3


def test_power_cap_data():
    profile = hardware.HARDWARE["H100"]
    cap = next(cap for cap in profile.power_caps if cap.watts == 400)
    # The GPUs drop from 5.6 to 3.2 kW, and the other 4.6 kW stays.
    assert profile.capped_power_share(cap) == pytest.approx(7.8 / 10.2)
    assert cap.speed == pytest.approx(0.821, abs=0.001)
    with pytest.raises(ScheduleInputError):
        cs.build_modes("B200", True)


def test_cbc_takes_over_when_highs_fails(monkeypatch):
    def broken(self, lp):
        raise RuntimeError("no HiGHS")

    monkeypatch.setattr(cs._WarmStartedHiGHS, "callSolver", broken)
    jobs = [cs.Job("a", 5, 3), cs.Job("b", 5, 4)]
    spec = _spec(limit=0.8)
    plan = _plan(jobs, spec, list(range(24)))
    _check(plan, jobs, spec)
    assert plan.solver_status == "optimal"
    assert plan.optimality_gap_usd is None


def test_invalid_clusters_are_rejected():
    job = cs.Job("a", 5, 3)
    for jobs, spec in (
        ([], _spec()),
        ([job, job], _spec()),
        ([replace(job, nodes=11)], _spec()),
        ([replace(job, hours=5, deadline_hours=4)], _spec()),
        ([replace(job, priority="urgent")], _spec()),
        ([job], _spec(limit=0.2)),
        ([job], _spec(idle=0.5, restart=0.4)),
    ):
        with pytest.raises(ScheduleInputError):
            _plan(jobs, spec, [10.0] * 24)


def test_example_jobs_fill_every_preset():
    for nodes in hardware.CLUSTER_UNIT_PRESETS:
        assert sum(job.nodes for job in cs.example_jobs(nodes)) == nodes


def test_cluster_api():
    from fastapi.testclient import TestClient

    import main

    client = TestClient(main.app)
    example = client.get("/cluster/example").json()
    assert (example["units"], len(example["jobs"])) == (512, 8)
    body = client.post("/cluster/optimize", json={"power_capping": False}).json()
    assert body["cluster"]["gpu_count"] == 4096
    assert body["cluster"]["meter_kw"] == pytest.approx(7050.24)
    assert body["power_limit_kw"] == pytest.approx(5287.68)
    assert body["same_work_completed"] is True
    assert body["optimized"]["peak_kw"] <= body["power_limit_kw"]
    assert body["optimized"]["cost_usd"] <= body["baseline"]["cost_usd"]
    # Hardware without cap measurements falls back to full speed.
    jobs = [{"name": "a", "nodes": 4, "hours": 3}]
    b200 = client.post("/cluster/optimize", json={"hardware": "B200", "units": 8, "jobs": jobs}).json()
    assert b200["power_capping"] is False
    for bad in ({"units": 8}, {"units": 2, "jobs": jobs}, {"power_limit_pct": 10}, {"hardware": "TPU"}):
        assert client.post("/cluster/optimize", json=bad).status_code == 422
