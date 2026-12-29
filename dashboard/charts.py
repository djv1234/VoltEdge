"""Charts of the stored backtest reports."""

from __future__ import annotations

from datetime import date
from typing import Any

import plotly.graph_objects as go

from dashboard.common import BASELINE_COLOR, CARBON_COLOR, GRID_COLOR, PRICE_COLOR, SCHEDULE_COLOR


def job_result(report: dict[str, Any], job_hours: int) -> dict[str, Any]:
    return next(item for item in report["results"] if item["job_hours"] == job_hours)


def cluster_row(report: dict[str, Any], limit_pct: float, policy: str) -> dict[str, Any]:
    return next(row for row in report["rows"] if row["limit_pct"] == limit_pct and row["policy"] == policy)


def _style(figure: go.Figure, height: int, y_title: str, x_title: str = "") -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 60, "r": 20, "t": 50, "b": 50},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
    )
    figure.update_xaxes(title_text=x_title, showgrid=False, zeroline=False)
    figure.update_yaxes(title_text=y_title, gridcolor=GRID_COLOR, zerolinecolor=BASELINE_COLOR)
    return figure


def build_monthly_chart(result: dict[str, Any]) -> go.Figure:
    """Average window cost per month, for the baseline and VoltEdge."""
    monthly = result["monthly_mean_cost_usd_per_mw"]
    months = [date.fromisoformat(f"{month}-01") for month in monthly]
    figure = go.Figure()
    for policy, name, color, dash in (
        ("run_now", "Start immediately", CARBON_COLOR, "dash"), ("voltedge", "VoltEdge", PRICE_COLOR, "solid"),
    ):
        figure.add_trace(
            go.Scatter(
                x=months, y=[values[policy] for values in monthly.values()], name=name, mode="lines",
                line={"color": color, "width": 2, "dash": dash}, hovertemplate="$%{y:,.0f}",
            )
        )
    figure.update_layout(hovermode="x unified")
    figure.update_xaxes(hoverformat="%B %Y")
    return _style(figure, 360, "USD per MW")


def build_submission_chart(result: dict[str, Any]) -> go.Figure:
    """Savings by the hour at which the job was submitted."""
    hours = result["by_submission_hour"]
    figure = go.Figure(
        go.Bar(
            x=[f"{hour}:00" for hour in hours], y=[values["voltedge"] for values in hours.values()],
            marker={"color": SCHEDULE_COLOR}, hovertemplate="Submitted at %{x}: %{y:.1f}% saved<extra></extra>",
        )
    )
    return _style(figure, 340, "Savings (%)", "Submission time in California")


def build_assumption_chart(report: dict[str, Any]) -> go.Figure:
    """Savings under each set of power assumptions, with the default highlighted."""
    items = report["scenarios"][::-1]
    values = [item["savings_pct"]["voltedge"] for item in items]
    figure = go.Figure(
        go.Bar(
            x=values, y=[item["label"] for item in items], orientation="h",
            marker={"color": [SCHEDULE_COLOR if item["key"] == "default" else BASELINE_COLOR for item in items]},
            text=[f"{value:.1f}%" for value in values], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: %{x:.1f}% saved<extra></extra>",
        )
    )
    _style(figure, 340, "", "Savings (%)")
    figure.update_xaxes(showgrid=True, gridcolor=GRID_COLOR, range=[0, max(values) * 1.12])
    figure.update_yaxes(automargin=True)
    return figure


def build_cluster_chart(report: dict[str, Any]) -> go.Figure:
    """Savings with and without power capping, by power limit."""
    limits = sorted({row["limit_pct"] for row in report["rows"]})
    names = [f"{limit:g}% power limit" if limit < 100 else "No power limit" for limit in limits]
    figure = go.Figure()
    for policy, name, color in (
        ("pausing", "Pausing only", PRICE_COLOR), ("capping", "Pausing and GPU power caps", SCHEDULE_COLOR),
    ):
        rows = [cluster_row(report, limit, policy) for limit in limits]
        values = [row["savings_pct"] for row in rows]
        figure.add_trace(
            go.Bar(
                x=names, y=values, name=name, marker={"color": color},
                text=[f"{value:.1f}%" for value in values], textposition="inside", insidetextanchor="start",
                textfont={"color": "white"},
                error_y={
                    "array": [row["savings_interval_pct"][1] - row["savings_pct"] for row in rows],
                    "arrayminus": [row["savings_pct"] - row["savings_interval_pct"][0] for row in rows],
                    "color": BASELINE_COLOR, "thickness": 1.5,
                },
                customdata=[[row["mean_cost_usd"], *row["savings_interval_pct"]] for row in rows],
                hovertemplate="%{y:.1f}% saved, 95% interval %{customdata[1]}% to %{customdata[2]}%<br>"
                "$%{customdata[0]:,.0f} per batch<extra>" + name + "</extra>",
            )
        )
    figure.update_layout(barmode="group", bargap=0.45, bargroupgap=0.05)
    return _style(figure, 380, "Savings compared with the queue (%)")
