"""VoltEdge dashboard. Talks to the FastAPI backend defined in main.py.

Run locally with:

    python -m streamlit run app.py
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv
from plotly.subplots import make_subplots

load_dotenv()

API_URL = os.getenv("VOLTEDGE_API_URL", "http://localhost:8000").rstrip("/")
REQUEST_TIMEOUT_SECONDS = 90

PRICE_COLOR = "#2a78d6"
CARBON_COLOR = "#eb6834"
SCHEDULE_COLOR = "#1baf7a"
BASELINE_COLOR = "#8a8984"
STRESS_COLOR = "#d03b3b"

FALLBACK_REGIONS = [{"code": "CAISO", "name": "California ISO", "timezone": "America/Los_Angeles"}]


CUSTOM_LOAD = "CUSTOM"
SINGLE_JOB, SHARED_CLUSTER = "Single job", "Shared cluster"
# One hue from light to dark, because the modes are ordered from slow to fast.
MODE_COLORS = {"400 W": "#a5dfc8", "500 W": "#4fc295", "full": "#0f7a54"}
MODE_LABELS = {"400 W": "Capped at 400 W", "500 W": "Capped at 500 W", "full": "Full speed"}


class BackendError(RuntimeError):
    """Raised when the API is unreachable or rejects a request."""


def _error_detail(response: requests.Response) -> str:
    """Extract a readable message from a FastAPI error payload."""
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        return response.text or f"HTTP {response.status_code}"
    if isinstance(detail, list):
        messages = []
        for item in detail:
            if isinstance(item, dict):
                location = ".".join(str(part) for part in item.get("loc", []) if part != "body")
                messages.append(f"{location}: {item.get('msg', 'invalid value')}")
            else:
                messages.append(str(item))
        return "; ".join(messages)
    return str(detail) if detail else f"HTTP {response.status_code}"


def _request(method: str, path: str, **kwargs: Any) -> Any:
    url = f"{API_URL}{path}"
    try:
        response = requests.request(method, url, timeout=REQUEST_TIMEOUT_SECONDS, **kwargs)
    except requests.ConnectionError as exc:
        raise BackendError(
            f"Cannot reach the VoltEdge API at {API_URL}. "
            "Start it with: python -m uvicorn main:app --port 8000"
        ) from exc
    except requests.Timeout as exc:
        raise BackendError(f"The VoltEdge API at {API_URL} timed out.") from exc
    except requests.RequestException as exc:
        raise BackendError(f"Request to the VoltEdge API failed: {exc}") from exc
    if response.status_code >= 400:
        raise BackendError(_error_detail(response))
    try:
        return response.json()
    except ValueError as exc:
        raise BackendError("The VoltEdge API returned a response that is not valid JSON.") from exc


@st.cache_data(ttl=600, show_spinner=False)
def fetch_regions() -> list[dict[str, str]]:
    return _request("GET", "/regions")


@st.cache_data(ttl=600, show_spinner=False)
def fetch_hardware() -> list[dict[str, Any]]:
    return _request("GET", "/hardware")


@st.cache_data(ttl=120, show_spinner=False)
def fetch_grid_metrics(region: str, horizon_key: str) -> dict[str, Any]:
    # horizon_key changes every hour, so the cache never serves a stale window.
    return _request("GET", "/grid/metrics", params={"region": region})


@st.cache_data(ttl=300, show_spinner=False)
def fetch_schedule(payload: dict[str, Any], horizon_key: str) -> dict[str, Any]:
    # Caching on the full payload also prevents duplicate rows in the database
    # when Streamlit reruns the script without a parameter change.
    return _request("POST", "/schedule/optimize", json=payload)


@st.cache_data(ttl=600, show_spinner=False)
def fetch_cluster_example(units: int) -> dict[str, Any]:
    return _request("GET", "/cluster/example", params={"units": units})


@st.cache_data(ttl=300, show_spinner=False)
def fetch_cluster_plan(payload: dict[str, Any], horizon_key: str) -> dict[str, Any]:
    return _request("POST", "/cluster/optimize", json=payload)


def fetch_history(limit: int = 10) -> dict[str, Any]:
    return _request("GET", "/schedule/history", params={"limit": limit})


def build_hourly_frame(schedule: dict[str, Any]) -> pd.DataFrame:
    """Flatten the API response into one row per forecast hour."""
    rows = []
    for index, hour in enumerate(schedule["hours"]):
        local = datetime.fromisoformat(hour["local_timestamp"]).replace(tzinfo=None)
        rows.append(
            {
                "index": index,
                "local_time": local,
                "label": local.strftime("%a %H:%M"),
                "tick": local.strftime("%H:%M"),
                "price": float(hour["price_usd_mwh"]),
                "carbon": float(hour["carbon_g_kwh"]),
                "stress_score": float(hour["stress_score"]),
                "is_stressed": bool(hour["is_stressed"]),
                "price_estimated": bool(hour.get("price_estimated", False)),
                "carbon_estimated": bool(hour.get("carbon_estimated", False)),
                "run": int(hour["run"]),
                "baseline_run": int(hour["baseline_run"]),
            }
        )
    frame = pd.DataFrame(rows)
    # A daylight-saving fall-back repeats one local hour. Keep category labels unique.
    if frame["label"].duplicated().any():
        frame["label"] = [f"{label} (+{index}h)" for label, index in zip(frame["label"], frame["index"])]
    return frame


def build_chart(frame: pd.DataFrame, deadline_hours: int) -> go.Figure:
    """Overlay schedule bars on the price curve and the carbon intensity line."""
    labels = frame["label"].tolist()
    figure = go.Figure()

    figure.add_trace(
        go.Bar(
            x=labels,
            y=frame["run"].tolist(),
            name="Optimized training hours",
            yaxis="y3",
            marker={"color": SCHEDULE_COLOR, "opacity": 0.30, "line": {"width": 0}},
            customdata=["GPUs running" if flag else "GPUs paused" for flag in frame["run"]],
            hovertemplate="%{customdata}<extra>Optimized schedule</extra>",
        )
    )
    figure.add_trace(
        go.Bar(
            x=labels,
            y=frame["baseline_run"].tolist(),
            name="Baseline (run immediately)",
            yaxis="y3",
            visible="legendonly",
            marker={
                "color": BASELINE_COLOR,
                "opacity": 0.30,
                "line": {"width": 0},
                "pattern": {"shape": "/", "fgcolor": BASELINE_COLOR, "fgopacity": 0.8},
            },
            customdata=["GPUs running" if flag else "GPUs idle" for flag in frame["baseline_run"]],
            hovertemplate="%{customdata}<extra>Baseline schedule</extra>",
        )
    )
    figure.add_trace(
        go.Bar(
            x=labels,
            y=[0.025 if flag else 0.0 for flag in frame["is_stressed"]],
            name="Stressed grid hour",
            yaxis="y3",
            marker={"color": STRESS_COLOR, "opacity": 0.95, "line": {"width": 0}},
            customdata=["Yes" if flag else "No" for flag in frame["is_stressed"]],
            hovertemplate="%{customdata}<extra>Grid stressed</extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=labels,
            y=frame["price"].tolist(),
            name="Electricity price (USD/MWh)",
            yaxis="y",
            mode="lines+markers",
            line={"color": PRICE_COLOR, "width": 2},
            marker={
                "size": 7,
                "symbol": ["circle-open" if flag else "circle" for flag in frame["price_estimated"]],
                "line": {"width": 1.5, "color": PRICE_COLOR},
            },
            customdata=[" (estimated)" if flag else "" for flag in frame["price_estimated"]],
            hovertemplate="$%{y:.2f}/MWh%{customdata}<extra>Price</extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=labels,
            y=frame["carbon"].tolist(),
            name="Carbon intensity (gCO2/kWh)",
            yaxis="y2",
            mode="lines+markers",
            line={"color": CARBON_COLOR, "width": 2, "dash": "dash"},
            marker={
                "size": 7,
                "symbol": ["diamond-open" if flag else "diamond" for flag in frame["carbon_estimated"]],
                "line": {"width": 1.5, "color": CARBON_COLOR},
            },
            customdata=[" (estimated)" if flag else "" for flag in frame["carbon_estimated"]],
            hovertemplate="%{y:.0f} gCO2/kWh%{customdata}<extra>Carbon</extra>",
        )
    )

    if deadline_hours < len(labels):
        # Category axes place label i at position i, so the boundary between the
        # last allowed hour and the first forbidden hour sits at deadline - 0.5.
        figure.add_vline(
            x=deadline_hours - 0.5,
            line={"color": BASELINE_COLOR, "width": 1.5, "dash": "dot"},
            annotation_text="Deadline",
            annotation_position="top",
        )

    tick_positions = labels[::2]
    tick_text = frame["tick"].tolist()[::2]
    figure.update_layout(
        barmode="overlay",
        bargap=0.06,
        height=520,
        hovermode="x unified",
        margin={"l": 60, "r": 70, "t": 70, "b": 50},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.03, "xanchor": "left", "x": 0.0},
        xaxis={
            "title": {"text": "Local time in grid region (hour starting)"},
            "type": "category",
            "categoryorder": "array",
            "categoryarray": labels,
            "tickmode": "array",
            "tickvals": tick_positions,
            "ticktext": tick_text,
            "showgrid": False,
        },
        yaxis={
            "title": {"text": "Electricity price (USD/MWh)"},
            "rangemode": "tozero",
            "showgrid": True,
            "gridcolor": "rgba(128,128,128,0.18)",
            "zeroline": False,
        },
        yaxis2={
            "title": {"text": "Carbon intensity (gCO2/kWh)"},
            "overlaying": "y",
            "side": "right",
            "rangemode": "tozero",
            "tickformat": ".0f",
            "showgrid": False,
            "zeroline": False,
        },
        yaxis3={
            "overlaying": "y",
            "range": [0, 1],
            "visible": False,
            "fixedrange": True,
        },
    )
    return figure


def render_cluster_inputs(profiles: list[dict[str, Any]]) -> dict[str, Any]:
    """Describe the cluster by hardware and size, or by its load at the meter."""
    by_code = {profile["code"]: profile for profile in profiles}
    choice = st.sidebar.selectbox(
        "Hardware",
        options=[*by_code, CUSTOM_LOAD],
        format_func=lambda code: by_code[code]["name"] if code in by_code else "Custom load in kW",
    )
    if choice == CUSTOM_LOAD:
        power_kw = st.sidebar.number_input(
            "Load at the meter (kW)", min_value=1.0, max_value=1_000_000.0, value=500.0, step=50.0,
            help="Total draw while the job runs, including cooling.",
        )
        return {"power_kw": float(power_kw)}

    profile = by_code[choice]
    units = st.sidebar.number_input(
        f"Number of {profile['unit']}s", min_value=1, max_value=10_000,
        value=32 if profile["unit"] == "node" else 4, step=1, key=f"units_{choice}",
    )
    pue = st.sidebar.number_input(
        "PUE", min_value=1.0, max_value=3.0, value=float(profile["default_pue"]), step=0.05, key=f"pue_{choice}",
        help="Total facility power divided by IT power. Covers cooling and electrical losses.",
    )
    it_kw = units * profile["it_kw_per_unit"]
    st.sidebar.caption(
        f"{units * profile['gpus_per_unit']:,} GPUs, {it_kw:,.1f} kW of IT load, {it_kw * pue:,.1f} kW at the meter"
    )
    return {"hardware": choice, "units": int(units), "pue": float(pue)}


def render_overhead_inputs() -> dict[str, float]:
    with st.sidebar.expander("Idle power and restarts", expanded=True):
        idle_pct = st.number_input(
            "Idle power (% of training power)", min_value=0.0, max_value=100.0, value=23.0, step=1.0,
            help="Default: an idle 8-GPU H100 server measured at 23% of its training power. "
            "Use 0 if paused servers are switched off or run other work.",
        )
        restart_minutes = st.number_input(
            "Restart time (minutes)", min_value=0.0, max_value=60.0, value=17.0, step=1.0,
            help="Published times range from about 5 to 31 minutes. They depend on checkpoint size and "
            "storage more than on the number of GPUs. Use 0 for free restarts.",
        )
        restart_pct = st.number_input(
            "Restart power (% of training power)", min_value=0.0, max_value=100.0, value=33.0, step=1.0,
            help="Default: top of the range measured on 64 GPUs. Use 100 for the worst case.",
        )
    return {
        "idle_power_pct": float(idle_pct),
        "restart_minutes": float(restart_minutes),
        "restart_power_pct": float(restart_pct),
    }


def render_region_input(regions: list[dict[str, str]]) -> str:
    names = {region["code"]: region["name"] for region in regions}
    return st.sidebar.selectbox(
        "Grid region",
        options=list(names),
        format_func=lambda code: f"{code} ({names[code]})",
    )


def render_sidebar(regions: list[dict[str, str]], profiles: list[dict[str, Any]]) -> dict[str, Any]:
    st.sidebar.header("Job configuration")
    region = render_region_input(regions)
    required_hours = st.sidebar.slider(
        "Required AI Training Hours", min_value=1, max_value=12, value=6, step=1
    )
    cluster = render_cluster_inputs(profiles)
    overheads = render_overhead_inputs()
    with st.sidebar.expander("Advanced"):
        deadline_hours = st.slider(
            "Deadline (hours from now)",
            min_value=1,
            max_value=24,
            value=24,
            step=1,
            help="The job must finish within this window.",
        )
        carbon_price = st.number_input(
            "Internal carbon price (USD per tonne CO2)",
            min_value=0.0,
            max_value=1_000.0,
            value=0.0,
            step=10.0,
            help="Zero optimizes purely on electricity cost. A positive value also penalizes emissions.",
        )
    st.sidebar.caption(f"API endpoint: {API_URL}")
    return {
        "region": region,
        "required_hours": int(required_hours),
        **cluster,
        **overheads,
        "deadline_hours": int(deadline_hours),
        "carbon_price_usd_per_tonne": float(carbon_price),
        "persist": True,
    }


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


def render_kpis(schedule: dict[str, Any]) -> None:
    metrics = schedule["metrics"]
    required_hours = schedule["required_hours"]
    baseline_carbon = metrics["baseline_carbon_kg"]
    carbon_pct = 100.0 * metrics["carbon_avoided_kg"] / baseline_carbon if baseline_carbon > 0 else 0.0

    first, second, third = st.columns(3)
    first.metric(
        "Total Cost Savings",
        f"{metrics['cost_savings_pct']:.1f}%",
        delta=f"${metrics['cost_savings_usd']:,.2f} vs. running now",
        border=True,
    )
    second.metric(
        "Carbon Avoided",
        f"{metrics['carbon_avoided_kg']:,.1f} kg CO2",
        delta=f"{carbon_pct:.1f}% vs. running now",
        border=True,
    )
    third.metric(
        "Stressed Grid Hours Avoided",
        f"{metrics['stressed_hours_avoided']} h",
        delta=(
            f"{metrics['optimized_stressed_hours']} of {required_hours} scheduled hours "
            "on a stressed grid"
        ),
        delta_color="off",
        delta_arrow="off",
        border=True,
    )

    fourth, fifth, sixth, seventh = st.columns(4)
    fourth.metric("Optimized 24-hour cost", f"${metrics['optimized_cost_usd']:,.2f}")
    fifth.metric("Baseline 24-hour cost", f"${metrics['baseline_cost_usd']:,.2f}")
    sixth.metric("Energy over 24 hours", f"{metrics['energy_kwh']:,.0f} kWh")
    seventh.metric("Pauses", f"{max(metrics['optimized_starts'] - 1, 0)}")
    # Escape dollar signs, because Streamlit reads a pair of them as math.
    st.caption(
        f"Costs cover the full 24 hours. Idle power: \\${metrics['optimized_idle_cost_usd']:,.2f} optimized, "
        f"\\${metrics['baseline_idle_cost_usd']:,.2f} baseline. Restarts: "
        f"\\${metrics['optimized_restart_cost_usd']:,.2f} optimized, "
        f"\\${metrics['baseline_restart_cost_usd']:,.2f} baseline."
    )


def render_live_status(grid: dict[str, Any]) -> None:
    current = grid["current"]
    summary = grid["summary"]
    peak_price_time = datetime.fromisoformat(summary["peak_price_local_timestamp"]).strftime("%a %H:%M")
    st.subheader("Live grid status")
    first, second, third, fourth = st.columns(4)
    first.metric("Current price", f"${current['price_usd_mwh']:.2f}/MWh")
    second.metric("Current carbon intensity", f"{current['carbon_g_kwh']:.0f} gCO2/kWh")
    third.metric("Current grid stress", current["stress_level"].capitalize())
    fourth.metric("Forecast price peak", f"${summary['max_price_usd_mwh']:.2f}", delta=peak_price_time, delta_color="off", delta_arrow="off")


def render_tables(frame: pd.DataFrame) -> None:
    with st.expander("Hourly schedule table"):
        table = pd.DataFrame(
            {
                "Local time": frame["label"],
                "Price (USD/MWh)": frame["price"],
                "Carbon (gCO2/kWh)": frame["carbon"],
                "Stress score": frame["stress_score"],
                "Grid stressed": frame["is_stressed"],
                "Price estimated": frame["price_estimated"],
                "Carbon estimated": frame["carbon_estimated"],
                "Optimized: run": frame["run"].astype(bool),
                "Baseline: run": frame["baseline_run"].astype(bool),
            }
        )
        st.dataframe(table, hide_index=True, width="stretch")

    with st.expander("Recent stored schedules"):
        try:
            history = fetch_history(limit=10)
        except BackendError as exc:
            st.warning(f"Schedule history is unavailable: {exc}")
            return
        if not history["schedules"]:
            st.write("No schedules stored yet.")
            return
        records = pd.DataFrame(history["schedules"])
        columns = [
            "created_at",
            "region",
            "required_hours",
            "hardware",
            "gpu_count",
            "power_kw",
            "optimized_cost_usd",
            "baseline_cost_usd",
            "cost_savings_pct",
            "carbon_avoided_kg",
            "stressed_hours_avoided",
            "solver_status",
        ]
        st.dataframe(records[[column for column in columns if column in records.columns]], hide_index=True, width="stretch")
        st.caption(f"Storage backend: {history['storage_backend']}")


def render_shared_cluster_sidebar(regions: list[dict[str, str]], profiles: list[dict[str, Any]]) -> dict[str, Any]:
    st.sidebar.header("Cluster configuration")
    region = render_region_input(regions)
    by_code = {profile["code"]: profile for profile in profiles if profile["unit"] == "node"}
    hardware = st.sidebar.selectbox("Hardware", options=list(by_code), format_func=lambda code: by_code[code]["name"])
    profile = by_code[hardware]
    presets = fetch_cluster_example(512)["unit_presets"]
    gpus = profile["gpus_per_unit"]
    size = st.sidebar.selectbox(
        "Cluster size",
        options=[*presets, "Custom"],
        index=len(presets) - 1,
        format_func=lambda n: n if n == "Custom" else f"{n} nodes ({n * gpus:,} GPUs)",
    )
    units = size
    if size == "Custom":
        units = st.sidebar.number_input("Number of nodes", min_value=32, max_value=10_000, value=64, step=32)
    pue = st.sidebar.number_input(
        "PUE", min_value=1.0, max_value=3.0, value=float(profile["default_pue"]), step=0.05, key=f"cluster_pue_{hardware}",
        help="Total facility power divided by IT power. Covers cooling and electrical losses.",
    )
    full_mw = units * profile["it_kw_per_unit"] * pue / 1000.0
    limit = st.sidebar.slider(
        "Shared power limit (% of full load)", min_value=25, max_value=100, value=75, step=5,
        help="75% matches the 25% reduction that utilities required in a 2025 field trial in Phoenix. "
        "That trial held it for 3 hours. Here it applies all day.",
    )
    st.sidebar.caption(
        f"{units * gpus:,} GPUs, {full_mw:.2f} MW at the meter at full load, {full_mw * limit / 100:.2f} MW allowed"
    )
    caps = profile["power_caps_watts"]
    capping = st.sidebar.toggle(
        "Allow GPU power capping",
        value=bool(caps),
        disabled=not caps,
        key=f"capping_{hardware}",
        help="Capped GPUs train more slowly but use less power. Speeds come from published H100 and H200 "
        "measurements. None were found for other hardware.",
    )
    overheads = render_overhead_inputs()
    with st.sidebar.expander("Advanced"):
        carbon_price = st.number_input(
            "Internal carbon price (USD per tonne CO2)", min_value=0.0, max_value=1_000.0, value=0.0, step=10.0,
            help="Zero optimizes purely on electricity cost. A positive value also penalizes emissions.",
        )
    st.sidebar.caption(f"API endpoint: {API_URL}")
    return {
        "region": region,
        "hardware": hardware,
        "units": int(units),
        "pue": float(pue),
        "power_limit_pct": float(limit),
        "power_capping": bool(capping),
        **overheads,
        "carbon_price_usd_per_tonne": float(carbon_price),
    }


def render_job_editor(units: int) -> list[dict[str, Any]]:
    """Editable job list. Returns the complete rows."""
    with st.expander("Jobs (edit, add, or remove rows)"):
        example = pd.DataFrame(fetch_cluster_example(units)["jobs"])
        edited = st.data_editor(
            example,
            key=f"jobs_{units}",
            num_rows="dynamic",
            hide_index=True,
            width="stretch",
            column_config={
                "name": st.column_config.TextColumn("Job", required=True),
                "nodes": st.column_config.NumberColumn("Nodes", min_value=1, max_value=units, step=1, required=True),
                "hours": st.column_config.NumberColumn("Hours at full speed", min_value=1, max_value=24, step=1, required=True),
                "deadline_hours": st.column_config.NumberColumn(
                    "Deadline (hours from now)", min_value=1, max_value=24, step=1, required=True, default=24
                ),
                "priority": st.column_config.SelectboxColumn(
                    "Priority", options=["high", "medium", "low"], required=True, default="medium"
                ),
                "flexible": st.column_config.CheckboxColumn(
                    "Flexible", default=True, help="If off, the job starts now and is never paused or capped."
                ),
            },
        )
        st.caption(
            "The job names, node counts, and flexibility come from a published 32-node field trial, scaled to this "
            "cluster. Hours and deadlines are examples."
        )
    complete = edited.dropna(subset=["name", "nodes", "hours", "deadline_hours", "priority"])
    return [
        {
            "name": str(row["name"]).strip(),
            "nodes": int(row["nodes"]),
            "hours": int(row["hours"]),
            "deadline_hours": int(row["deadline_hours"]),
            "priority": str(row["priority"]),
            "flexible": bool(row["flexible"]) if pd.notna(row["flexible"]) else True,
        }
        for row in complete.to_dict("records")
    ]


def build_cluster_chart(plan: dict[str, Any]) -> go.Figure:
    """Price, cluster load, and one row per job, on a shared time axis."""
    times = [datetime.fromisoformat(hour["local_timestamp"]).replace(tzinfo=None) for hour in plan["hours"]]
    positions = list(range(len(times)))
    labels = [moment.strftime("%a %H:%M") for moment in times]
    jobs = plan["optimized"]["jobs"]
    figure = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.22, 0.28, 0.50],
        subplot_titles=("Electricity price (USD/MWh)", "Cluster load (MW)", "Jobs"),
    )
    figure.add_trace(
        go.Scatter(
            x=positions, y=[hour["price_usd_mwh"] for hour in plan["hours"]], mode="lines+markers", name="Price",
            line={"color": PRICE_COLOR, "width": 2}, marker={"size": 6}, showlegend=False,
            customdata=labels, hovertemplate="%{customdata}: $%{y:.2f}/MWh<extra>Price</extra>",
        ),
        row=1, col=1,
    )
    for key, name, color, dash in (
        ("baseline", "Queue load", BASELINE_COLOR, "dash"), ("optimized", "VoltEdge load", SCHEDULE_COLOR, "solid"),
    ):
        figure.add_trace(
            go.Scatter(
                x=positions, y=[value / 1000.0 for value in plan[key]["load_kw"]], mode="lines", name=name,
                line={"color": color, "width": 2, "dash": dash, "shape": "hvh"},
                customdata=labels, hovertemplate="%{customdata}: %{y:.2f} MW<extra>" + name + "</extra>",
            ),
            row=2, col=1,
        )
    limit_mw = plan["power_limit_kw"] / 1000.0
    figure.add_hline(
        y=limit_mw, row=2, col=1, line={"color": STRESS_COLOR, "width": 1.5, "dash": "dot"},
        annotation_text=f"Limit {limit_mw:.2f} MW", annotation_position="top left",
    )
    figure.update_yaxes(rangemode="tozero", range=[0, limit_mw * 1.25], row=2, col=1)

    names = [f"{job['name']} ({job['nodes']} nodes)" for job in jobs]
    for mode, color in MODE_COLORS.items():
        cells = [(x, name) for job, name in zip(jobs, names) for x, value in enumerate(job["modes"]) if value == mode]
        if not cells:
            continue
        figure.add_trace(
            go.Bar(
                x=[1] * len(cells), base=[x - 0.5 for x, _ in cells], y=[name for _, name in cells],
                orientation="h", name=MODE_LABELS[mode], width=0.7,
                marker={"color": color, "line": {"width": 1, "color": "rgba(255,255,255,0.8)"}},
                customdata=[labels[x] for x, _ in cells],
                hovertemplate="%{customdata}: " + MODE_LABELS[mode] + "<extra>%{y}</extra>",
            ),
            row=3, col=1,
        )
    figure.update_yaxes(categoryorder="array", categoryarray=names[::-1], range=[-0.5, len(names) - 0.5], row=3, col=1)
    figure.update_xaxes(
        range=[-0.5, len(positions) - 0.5], tickmode="array", tickvals=positions[::2],
        ticktext=[moment.strftime("%H:%M") for moment in times][::2], showgrid=False, zeroline=False,
    )
    figure.update_xaxes(title_text="Local time in grid region (hour starting)", row=3, col=1)
    figure.update_yaxes(gridcolor="rgba(128,128,128,0.18)", zeroline=False)
    figure.update_layout(
        barmode="overlay", height=430 + 36 * len(jobs), margin={"l": 60, "r": 30, "t": 80, "b": 50},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.06, "xanchor": "left", "x": 0.0},
    )
    figure.update_annotations(selector={"yanchor": "bottom", "xref": "paper"}, font={"size": 13})
    return figure


def render_shared_cluster(regions: list[dict[str, str]], profiles: list[dict[str, Any]], horizon_key: str) -> None:
    config = render_shared_cluster_sidebar(regions, profiles)
    jobs = render_job_editor(config["units"])
    if not jobs:
        st.info("Add at least one job to build a schedule.")
        return
    with st.spinner("Scheduling all jobs. This can take several seconds."):
        plan = fetch_cluster_plan({**config, "jobs": jobs}, horizon_key)
    render_source_banner(plan)

    optimized, baseline = plan["optimized"], plan["baseline"]
    missed = sum(optimized["unfinished_node_hours"].values())
    queue_missed = sum(baseline["unfinished_node_hours"].values())
    comparable = plan["same_work_completed"]
    if missed > 0.01:
        st.warning(
            f"Not everything fits before its deadline. {missed:,.0f} node-hours stay unfinished, "
            f"compared with {queue_missed:,.0f} for the queue. Higher priorities were served first."
        )
    if not comparable:
        st.info("The two schedules complete different amounts of work, so their costs are not directly comparable.")
    carbon_pct = 100.0 * plan["carbon_avoided_kg"] / baseline["carbon_kg"] if baseline["carbon_kg"] > 0 else 0.0
    first, second, third = st.columns(3)
    first.metric(
        "Total Cost Savings",
        f"{plan['cost_savings_pct']:.1f}%" if comparable else "Not comparable",
        delta=f"${plan['cost_savings_usd']:,.2f} vs. the queue" if comparable else None,
        border=True,
    )
    second.metric(
        "Carbon Avoided",
        f"{plan['carbon_avoided_kg'] / 1000.0:,.2f} t CO2" if comparable else "Not comparable",
        delta=f"{carbon_pct:.1f}% vs. the queue" if comparable else None,
        border=True,
    )
    third.metric(
        "Peak Load", f"{optimized['peak_kw'] / 1000.0:.2f} MW",
        delta=f"limit {plan['power_limit_kw'] / 1000.0:.2f} MW", delta_color="off", delta_arrow="off", border=True,
    )
    fourth, fifth, sixth = st.columns(3)
    fourth.metric("Optimized 24-hour cost", f"${optimized['cost_usd']:,.2f}")
    fifth.metric("Queue 24-hour cost", f"${baseline['cost_usd']:,.2f}")
    sixth.metric("Energy over 24 hours", f"{optimized['energy_kwh'] / 1000.0:,.1f} MWh")
    st.caption(
        "Queue: every job starts as early as the limits allow, in priority order, without pausing or capping. "
        "Costs cover the whole cluster, including idle nodes."
    )

    st.subheader(f"24-hour cluster schedule for {plan['region_name']}")
    st.plotly_chart(build_cluster_chart(plan), width="stretch")
    st.caption("Blank cells mean the job is waiting, paused, or finished. A restart uses the end of the hour before a job resumes.")

    def finish(job: dict[str, Any]) -> str:
        return f"{job['finish_hour']} h" if job["finish_hour"] is not None else f"{job['unfinished_hours']:.1f} h left"

    st.dataframe(
        pd.DataFrame(
            {
                "Job": [job["name"] for job in optimized["jobs"]],
                "Priority": [job["priority"] for job in optimized["jobs"]],
                "Nodes": [job["nodes"] for job in optimized["jobs"]],
                "Deadline": [f"{job['deadline_hours']} h" for job in optimized["jobs"]],
                "Finishes, VoltEdge": [finish(job) for job in optimized["jobs"]],
                "Finishes, queue": [finish(job) for job in baseline["jobs"]],
                "Pauses": [job["pauses"] for job in optimized["jobs"]],
                "Hours at full speed": [job["modes"].count("full") for job in optimized["jobs"]],
                "Hours capped": [sum(mode not in (None, "full") for mode in job["modes"]) for job in optimized["jobs"]],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    gap = plan["optimality_gap_usd"]
    quality = {
        "optimal": "Solver status: optimal, within 0.5% of the best possible cost.",
        "time_limit": "Solver status: stopped at the time limit with a valid schedule.",
    }[plan["solver_status"]]
    # Escape the dollar sign, because Streamlit reads a pair of them as math.
    st.caption(quality + (f" At most \\${gap:,.2f} above the best possible cost." if gap is not None else ""))


def main() -> None:
    st.set_page_config(page_title="VoltEdge", page_icon=":zap:", layout="wide")
    st.title("VoltEdge")
    st.caption("Intelligent Workload Scheduler and Grid Arbitrage Engine")

    try:
        regions = fetch_regions()
        profiles = fetch_hardware()
    except BackendError as exc:
        st.error(str(exc))
        st.stop()
    if not regions:
        regions = FALLBACK_REGIONS

    horizon_key = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H")
    view = st.sidebar.radio("View", options=[SINGLE_JOB, SHARED_CLUSTER], horizontal=True)
    if view == SHARED_CLUSTER:
        try:
            render_shared_cluster(regions, profiles, horizon_key)
        except BackendError as exc:
            st.error(str(exc))
        return

    config = render_sidebar(regions, profiles)

    if config["required_hours"] > config["deadline_hours"]:
        st.error(
            f"The job needs {config['required_hours']} compute hours but the deadline allows only "
            f"{config['deadline_hours']}. Extend the deadline or reduce the training hours."
        )
        st.stop()

    try:
        with st.spinner("Optimizing schedule"):
            schedule = fetch_schedule(config, horizon_key)
            grid = fetch_grid_metrics(config["region"], horizon_key)
    except BackendError as exc:
        st.error(str(exc))
        st.stop()

    render_source_banner(schedule)

    render_kpis(schedule)
    st.caption(
        "Baseline: the job starts now and runs without pausing. "
        "Savings compare the optimized schedule against that baseline."
    )

    frame = build_hourly_frame(schedule)
    st.subheader(f"24-hour schedule for {schedule['region_name']}")
    st.plotly_chart(build_chart(frame, schedule["deadline_hours"]), width="stretch")
    st.caption(
        "Green bars mark the hours when the GPUs run. Red ticks along the bottom mark stressed grid hours. "
        "Price uses the left axis and carbon intensity uses the right axis. "
        "Hollow markers show estimated values. "
        "Select the baseline in the legend to compare."
    )

    render_live_status(grid)
    render_tables(frame)

    st.caption(
        f"Solver status: {schedule['solver_status']}. "
        f"Storage backend: {schedule['storage_backend']}. "
        f"Schedule stored: {'yes' if schedule['persisted'] else 'no'}."
    )


main()
