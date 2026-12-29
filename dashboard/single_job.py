"""Page: find the cheapest hours for one training job."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.api import (
    BackendError,
    fetch_grid_metrics,
    fetch_hardware,
    fetch_history,
    fetch_regions,
    fetch_schedule,
    horizon_key,
)
from dashboard.common import (
    BASELINE_COLOR,
    CARBON_COLOR,
    OVERHEAD_DEFAULTS,
    PRICE_COLOR,
    SCHEDULE_COLOR,
    STRESS_COLOR,
    api_caption,
    render_overhead_inputs,
    render_region_input,
    render_source_banner,
    render_submission_input,
    scenario_picker,
)

CUSTOM_LOAD = "CUSTOM"
PREFIX = "job_"
SCENARIOS = {
    "Typical job": {"hours": 6, "deadline": 24, **OVERHEAD_DEFAULTS},
    "Evening start": {"submit": "18:00"},
    "Tight deadline": {"submit": "18:00", "deadline": 8},
    "Slow restarts": {"restart_minutes": 31.0, "restart_pct": 100.0},
    "Servers switched off": {"idle_pct": 0.0, "restart_minutes": 0.0},
    "Price on carbon": {"carbon_price": 200.0},
}
NOTES = {
    "Typical job": "Six hours of training at any time in the next 24 hours.",
    "Evening start": "Submitted at 18:00, when prices are high and waiting pays off most.",
    "Tight deadline": "Also submitted at 18:00, but it must finish within 8 hours, before prices fall.",
    "Slow restarts": "Every pause costs 31 minutes at full power, the worst case in the published evidence.",
    "Servers switched off": "Paused servers use no power and restart for free. This is how simple estimates inflate savings.",
    "Price on carbon": "Emissions cost \\$200 per tonne, so cleaner hours become more attractive.",
}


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


def render_sidebar(regions: list[dict[str, str]], profiles: list[dict[str, Any]]) -> dict[str, Any]:
    st.sidebar.header("Job configuration")
    region = render_region_input(regions)
    submission = render_submission_input(PREFIX)
    required_hours = st.sidebar.slider(
        "Required AI Training Hours", min_value=1, max_value=12, step=1, key=PREFIX + "hours"
    )
    cluster = render_cluster_inputs(profiles)
    overheads = render_overhead_inputs(PREFIX)
    with st.sidebar.expander("Advanced"):
        deadline_hours = st.slider(
            "Deadline (hours from now)",
            min_value=1,
            max_value=24,
            step=1,
            key=PREFIX + "deadline",
            help="The job must finish within this window.",
        )
        carbon_price = st.number_input(
            "Internal carbon price (USD per tonne CO2)",
            min_value=0.0,
            max_value=1_000.0,
            step=10.0,
            key=PREFIX + "carbon_price",
            help="Zero optimizes purely on electricity cost. A positive value also penalizes emissions.",
        )
    api_caption()
    return {
        "region": region,
        **submission,
        "required_hours": int(required_hours),
        **cluster,
        **overheads,
        "deadline_hours": int(deadline_hours),
        "carbon_price_usd_per_tonne": float(carbon_price),
        "persist": True,
    }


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
    st.subheader("Grid conditions now")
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
        st.download_button("Download as CSV", table.to_csv(index=False), "voltedge_schedule.csv", "text/csv")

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


def render() -> None:
    st.title("One job")
    scenario_picker(SCENARIOS, NOTES, PREFIX)
    config = render_sidebar(fetch_regions(), fetch_hardware())
    if config["required_hours"] > config["deadline_hours"]:
        st.error(
            f"The job needs {config['required_hours']} compute hours but the deadline allows only "
            f"{config['deadline_hours']}. Extend the deadline or reduce the training hours."
        )
        return

    with st.spinner("Optimizing schedule"):
        schedule = fetch_schedule(config, horizon_key())
        grid = fetch_grid_metrics(config["region"], horizon_key())
    render_source_banner(schedule)
    render_kpis(schedule)
    st.caption(
        "Baseline: the job starts now and runs without pausing. Savings depend heavily on the time of day, "
        "because a job submitted at a cheap hour has little to gain by waiting."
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


try:
    render()
except BackendError as exc:
    st.error(str(exc))
