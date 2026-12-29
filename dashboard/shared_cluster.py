"""Page: schedule many jobs on one cluster under a shared power limit."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dashboard.api import (
    BackendError,
    fetch_cluster_example,
    fetch_cluster_plan,
    fetch_hardware,
    fetch_regions,
    horizon_key,
)
from dashboard.common import (
    BASELINE_COLOR,
    DOCS_URL,
    GRID_COLOR,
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

PREFIX = "cluster_"
SCENARIOS = {
    "Shared power limit": {"limit": 75, "capping": True, **OVERHEAD_DEFAULTS},
    "Evening start": {"submit": "18:00"},
    "Power shortage": {"limit": 50},
    "Without capping": {"capping": False},
    "No power limit": {"limit": 100},
    "Price on carbon": {"carbon_price": 200.0},
}
NOTES = {
    "Shared power limit": "Eight jobs share 75% of the power that the full cluster could draw.",
    "Evening start": "The same jobs submitted at 18:00, when prices are high.",
    "Power shortage": "At 50% not everything fits. Strict priorities decide which jobs give way.",
    "Without capping": "Jobs can only run at full speed or pause. Compare the cost with the first scenario.",
    "No power limit": "All nodes may run at full speed at once.",
    "Price on carbon": "Emissions cost \\$200 per tonne, so cleaner hours become more attractive.",
}
# One hue from light to dark, because the modes are ordered from slow to fast.
MODE_COLORS = {"400 W": "#a5dfc8", "500 W": "#4fc295", "full": "#0f7a54"}
MODE_LABELS = {"400 W": "Capped at 400 W", "500 W": "Capped at 500 W", "full": "Full speed"}


def render_shared_cluster_sidebar(regions: list[dict[str, str]], profiles: list[dict[str, Any]]) -> dict[str, Any]:
    st.sidebar.header("Cluster configuration")
    region = render_region_input(regions)
    submission = render_submission_input(PREFIX)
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
        "Shared power limit (% of full load)", min_value=25, max_value=100, step=5, key=PREFIX + "limit",
        help="75% matches the 25% reduction that utilities required in a 2025 field trial in Phoenix. "
        "That trial held it for 3 hours. Here it applies all day.",
    )
    st.sidebar.caption(
        f"{units * gpus:,} GPUs, {full_mw:.2f} MW at the meter at full load, {full_mw * limit / 100:.2f} MW allowed"
    )
    caps = profile["power_caps_watts"]
    capping = False
    if caps:
        capping = st.sidebar.toggle(
            "Allow GPU power capping",
            key=PREFIX + "capping",
            help="Capped GPUs train more slowly but use less power. Speeds come from published H100 and H200 "
            "measurements.",
        )
    else:
        st.sidebar.caption("Power capping is off, because no published measurements were found for this hardware.")
    overheads = render_overhead_inputs(PREFIX)
    with st.sidebar.expander("Advanced"):
        carbon_price = st.number_input(
            "Internal carbon price (USD per tonne CO2)", min_value=0.0, max_value=1_000.0, step=10.0, key=PREFIX + "carbon_price",
            help="Zero optimizes purely on electricity cost. A positive value also penalizes emissions.",
        )
    api_caption()
    return {
        "region": region,
        **submission,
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
            "The job names, node counts, and flexibility come from a [published field trial]"
            f"(https://arxiv.org/abs/2507.00909), scaled to this cluster. Hours and deadlines are examples. "
            f"[Method and limits]({DOCS_URL}/cluster.md)"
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
    figure.update_yaxes(gridcolor=GRID_COLOR, zeroline=False)
    figure.update_layout(
        barmode="overlay", height=430 + 36 * len(jobs), margin={"l": 60, "r": 30, "t": 80, "b": 50},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.06, "xanchor": "left", "x": 0.0},
    )
    figure.update_annotations(selector={"yanchor": "bottom", "xref": "paper"}, font={"size": 13})
    return figure


def render() -> None:
    st.title("Shared cluster")
    scenario_picker(SCENARIOS, NOTES, PREFIX)
    config = render_shared_cluster_sidebar(fetch_regions(), fetch_hardware())
    jobs = render_job_editor(config["units"])
    if not jobs:
        st.info("Add at least one job to build a schedule.")
        return
    with st.spinner("Scheduling all jobs. This can take several seconds."):
        plan = fetch_cluster_plan({**config, "jobs": jobs}, horizon_key())
    render_source_banner(plan)

    optimized, baseline = plan["optimized"], plan["baseline"]
    missed = sum(optimized["unfinished_node_hours"].values())
    queue_missed = sum(baseline["unfinished_node_hours"].values())
    comparable = plan["same_work_completed"]
    needed = sum(job["nodes"] * job["hours"] for job in optimized["jobs"])
    done, queue_done = needed - missed, needed - queue_missed
    if missed > 0.01:
        st.warning(
            f"Not everything fits before its deadline. {missed:,.0f} of {needed:,} node-hours stay unfinished. "
            "Higher priorities were served first."
        )
    first, second, third = st.columns(3)
    if comparable:
        carbon_pct = 100.0 * plan["carbon_avoided_kg"] / baseline["carbon_kg"] if baseline["carbon_kg"] > 0 else 0.0
        first.metric(
            "Total Cost Savings", f"{plan['cost_savings_pct']:.1f}%",
            delta=f"${plan['cost_savings_usd']:,.2f} vs. the queue", border=True,
        )
        second.metric(
            "Carbon Avoided", f"{plan['carbon_avoided_kg'] / 1000.0:,.2f} t CO2",
            delta=f"{carbon_pct:.1f}% vs. the queue", border=True,
        )
    else:
        # Total costs are not comparable when the schedules finish different amounts of work.
        first.metric(
            "Work Completed", f"{100.0 * done / needed:.0f}%",
            delta=f"{done - queue_done:,.0f} node-hours vs. the queue", border=True,
        )
        second.metric(
            "Cost per Completed Node-hour", f"${optimized['cost_usd'] / done:.2f}" if done else "None",
            delta=f"queue ${baseline['cost_usd'] / queue_done:.2f}" if queue_done else None,
            delta_color="off", delta_arrow="off", border=True,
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

    table = pd.DataFrame(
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
    )
    st.dataframe(table, hide_index=True, width="stretch")
    hourly = pd.DataFrame(
        {job["name"]: [mode or "" for mode in job["modes"]] for job in optimized["jobs"]},
        index=pd.Index([hour["local_timestamp"] for hour in plan["hours"]], name="local_time"),
    )
    hourly.insert(0, "price_usd_mwh", [hour["price_usd_mwh"] for hour in plan["hours"]], True)
    hourly.insert(1, "load_kw", optimized["load_kw"], True)
    st.download_button("Download hourly plan as CSV", hourly.to_csv(), "voltedge_cluster_plan.csv", "text/csv")
    gap = plan["optimality_gap_usd"]
    quality = {
        "optimal": "Solver status: optimal, within 0.5% of the best possible cost.",
        "time_limit": "Solver status: stopped at the time limit with a valid schedule.",
    }[plan["solver_status"]]
    # Escape the dollar sign, because Streamlit reads a pair of them as math.
    st.caption(quality + (f" At most \\${gap:,.2f} above the best possible cost." if gap is not None else ""))


try:
    render()
except BackendError as exc:
    st.error(str(exc))
