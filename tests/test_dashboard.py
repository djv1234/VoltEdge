"""Tests that run every dashboard page against the built-in API."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def simulated_grid(tmp_path, monkeypatch):
    monkeypatch.setenv("VOLTEDGE_API_URL", "")
    monkeypatch.setenv("VOLTEDGE_GRID_SOURCE", "simulation")
    monkeypatch.setenv("VOLTEDGE_SQLITE_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("SUPABASE_URL", "")
    monkeypatch.setenv("SUPABASE_KEY", "")


def _open(page):
    return AppTest.from_file(str(ROOT / "dashboard" / page), default_timeout=90).run()


def _check(page):
    assert not page.exception, page.exception
    assert not page.error, page.error[0].value


def _input(widgets, label):
    return next(widget for widget in widgets if widget.label == label)


def test_app_opens_on_the_overview():
    page = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    _check(page)
    assert page.title[0].value == "VoltEdge"


def test_results_show_the_stored_backtest():
    page = _open("results.py")
    _check(page)
    assert page.metric[0].value == "31.5%"


def test_method_page():
    _check(_open("method.py"))


def test_single_job_scenarios_fill_in_the_inputs():
    page = _open("single_job.py")
    _check(page)
    scenarios = page.button_group[0]
    page = scenarios.set_value("Tight deadline").run()
    _check(page)
    assert _input(page.slider, "Deadline (hours from now)").value == 8
    assert _input(page.selectbox, "Submission time").value == "18:00"
    page = page.button_group[0].set_value("Slow restarts").run()
    _check(page)
    assert _input(page.slider, "Deadline (hours from now)").value == 24
    assert _input(page.number_input, "Restart time (minutes)").value == 31.0


def test_single_job_explains_an_impossible_deadline():
    page = _open("single_job.py")
    page = _input(page.slider, "Deadline (hours from now)").set_value(3).run()
    assert "Extend the deadline" in page.error[0].value


def test_shared_cluster_shows_work_completed_when_power_is_short():
    page = _open("shared_cluster.py")
    _check(page)
    assert page.metric[0].label == "Total Cost Savings"
    page = page.button_group[0].set_value("Power shortage").run()
    _check(page)
    assert page.metric[0].label == "Work Completed"
    assert "Higher priorities" in page.warning[0].value


def test_shared_cluster_without_cap_measurements():
    page = _open("shared_cluster.py")
    page = _input(page.selectbox, "Hardware").select("B200").run()
    _check(page)
    assert not page.toggle


def test_api_address_comes_from_dotenv(tmp_path, monkeypatch):
    monkeypatch.delenv("VOLTEDGE_API_URL")
    shutil.copy(ROOT / "app.py", tmp_path / "app.py")
    shutil.copytree(ROOT / "dashboard", tmp_path / "dashboard", ignore=shutil.ignore_patterns("__pycache__"))
    # Port 9 has no listener, so the dashboard reports the address it tried.
    (tmp_path / ".env").write_text("VOLTEDGE_API_URL=http://127.0.0.1:9\n", encoding="utf-8")
    AppTest.from_file(str(tmp_path / "app.py"), default_timeout=90).run()
    assert os.environ["VOLTEDGE_API_URL"] == "http://127.0.0.1:9"
    from dashboard import api

    api.fetch_regions.clear()
    assert "http://127.0.0.1:9" in _open("single_job.py").error[0].value
