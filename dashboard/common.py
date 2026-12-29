"""Colors, inputs, and messages shared by the dashboard pages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from dashboard.api import external_api_url, uses_simulation

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_URL = "https://github.com/djv1234/VoltEdge"
DOCS_URL = f"{REPOSITORY_URL}/blob/main/docs"

PRICE_COLOR = "#2a78d6"
CARBON_COLOR = "#eb6834"
SCHEDULE_COLOR = "#1baf7a"
BASELINE_COLOR = "#8a8984"
STRESS_COLOR = "#d03b3b"
GRID_COLOR = "rgba(128,128,128,0.18)"

OVERHEAD_DEFAULTS = {"submit": "Now", "idle_pct": 23.0, "restart_minutes": 17.0, "restart_pct": 33.0, "carbon_price": 0.0}


@st.cache_data(show_spinner=False)
def load_results(name: str) -> dict[str, Any]:
    """Read a backtest report that is stored in the repository."""
    return json.loads((ROOT / "docs" / "backtest" / name).read_text(encoding="utf-8"))


def scenario_picker(scenarios: dict[str, dict[str, Any]], notes: dict[str, str], prefix: str) -> None:
    """Buttons that fill in the sidebar. Every input stays editable afterwards.

    ``scenarios`` maps a name to widget values. The first one holds all defaults.
    Widget keys are ``prefix`` plus the value's name.
    """
    names = list(scenarios)
    defaults = scenarios[names[0]]
    for key, value in defaults.items():
        st.session_state.setdefault(prefix + key, value)

    def apply() -> None:
        chosen = st.session_state[prefix + "scenario"] or names[0]
        for key, value in {**defaults, **scenarios[chosen]}.items():
            st.session_state[prefix + key] = value

    chosen = st.pills("Try a scenario", names, default=names[0], key=prefix + "scenario", on_change=apply)
    st.caption(notes[chosen or names[0]] + " Change any setting in the sidebar.")


def api_caption() -> None:
    if external_api_url():
        st.sidebar.caption(f"API endpoint: {external_api_url()}")


def render_overhead_inputs(prefix: str) -> dict[str, float]:
    with st.sidebar.expander("Idle power and restarts", expanded=False):
        idle_pct = st.number_input(
            "Idle power (% of training power)", min_value=0.0, max_value=100.0, step=1.0, key=prefix + "idle_pct",
            help="Default: an idle 8-GPU H100 server measured at 23% of its training power. "
            "Use 0 if paused servers are switched off or run other work.",
        )
        restart_minutes = st.number_input(
            "Restart time (minutes)", min_value=0.0, max_value=60.0, step=1.0, key=prefix + "restart_minutes",
            help="Published times range from about 5 to 31 minutes. They depend on checkpoint size and "
            "storage more than on the number of GPUs. Use 0 for free restarts.",
        )
        restart_pct = st.number_input(
            "Restart power (% of training power)", min_value=0.0, max_value=100.0, step=1.0, key=prefix + "restart_pct",
            help="Default: top of the range measured on 64 GPUs. Use 100 for the worst case.",
        )
    return {
        "idle_power_pct": float(idle_pct),
        "restart_minutes": float(restart_minutes),
        "restart_power_pct": float(restart_pct),
    }


def render_submission_input(prefix: str) -> dict[str, int]:
    """Start time of the 24-hour window. Live data always starts now."""
    if not uses_simulation():
        return {}
    choice = st.sidebar.selectbox(
        "Submission time",
        options=["Now", *(f"{hour:02d}:00" for hour in range(24))],
        key=prefix + "submit",
        help="Local time in the grid region. Savings depend on it, because prices follow a daily cycle.",
    )
    return {} if choice == "Now" else {"submit_hour": int(choice[:2])}


def render_region_input(regions: list[dict[str, str]]) -> str:
    names = {region["code"]: region["name"] for region in regions}
    return st.sidebar.selectbox(
        "Grid region",
        options=list(names),
        format_func=lambda code: f"{code} ({names[code]})",
    )


def render_source_banner(schedule: dict[str, Any]) -> None:
    """State where the grid data comes from and how much of it is estimated."""
    hours = len(schedule["hours"])
    if schedule.get("source_notice"):
        st.warning(schedule["source_notice"])
    if schedule["source"] == "simulation":
        st.info(
            "Grid data source: built-in simulation. Prices and carbon intensity are synthetic, "
            "not live market data."
        )
        return
    estimated_prices = schedule.get("estimated_price_hours", 0)
    estimated_carbon = schedule.get("estimated_carbon_hours", 0)
    st.success(
        f"Grid data source: {schedule['source']}. "
        f"Prices: {hours - estimated_prices} of {hours} hours are published day-ahead market prices"
        + (
            f", {estimated_prices} are estimates that reuse the same hour from the latest published day. "
            if estimated_prices
            else ". "
        )
        + f"Carbon intensity: {estimated_carbon} of {hours} hours are estimates calculated from the "
        "most recent published fuel mix for the same hour of day."
    )
