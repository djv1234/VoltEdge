"""Page: interactive view of the backtests on real CAISO prices."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.charts import (
    build_assumption_chart,
    build_cluster_chart,
    build_monthly_chart,
    build_submission_chart,
    cluster_row,
    job_result,
)
from dashboard.common import DOCS_URL, load_results

single = load_results("summary.json")
cluster = load_results("cluster.json")

st.title("Results on real prices")
st.write(
    f"Both backtests replay {single['price_hours']:,} hours of real day-ahead prices from California's grid operator, "
    "CAISO. The scheduler sees only the prices that were published at that moment, then pays the actual prices."
)
job_tab, cluster_tab, assumption_tab = st.tabs(["One job", "Shared cluster", "Assumptions"])

with job_tab:
    lengths = [item["job_hours"] for item in single["results"]]
    hours = st.segmented_control(
        "Job length", lengths, default=single["chart_job_hours"], format_func=lambda value: f"{value} hours"
    )
    result = job_result(single, hours or single["chart_job_hours"])
    columns = st.columns(4)
    for column, (label, value) in zip(
        columns,
        (
            ("Saved, any hour", result["savings_pct"]["voltedge"]),
            ("Saved, workday hours", result["workday"]["voltedge"]),
            ("Saved without pausing", result["savings_pct"]["one_block"]),
            ("Saved with perfect foresight", result["savings_pct"]["perfect_foresight"]),
        ),
    ):
        column.metric(label, f"{value:.1f}%", border=True)
    st.caption(
        f"{result['jobs']:,} jobs, one submitted every hour. Compared with starting immediately. "
        "Workday jobs are submitted Monday to Friday, 09:00 to 16:59."
    )
    st.subheader("Savings depend on when the job is submitted")
    st.plotly_chart(build_submission_chart(result), width="stretch")
    st.subheader("Average cost by month")
    st.plotly_chart(build_monthly_chart(result), width="stretch")
    st.caption(
        "Per megawatt of load over 24 hours. In some spring months the average is below zero, because surplus "
        "solar power pushed wholesale prices negative."
    )

with cluster_tab:
    capped, paused = cluster_row(cluster, 75, "capping"), cluster_row(cluster, 75, "pausing")
    free = cluster_row(cluster, 100, "pausing")
    st.subheader("Slowing GPUs down recovers what a power limit takes away")
    st.plotly_chart(build_cluster_chart(cluster), width="stretch")
    st.write(
        f"With 75% of full power, capping cuts the average batch from \\${paused['mean_cost_usd']:,.0f} to "
        f"\\${capped['mean_cost_usd']:,.0f}. That is close to the \\${free['mean_cost_usd']:,.0f} of a cluster "
        "with no limit that can only pause."
    )
    st.caption(
        f"{cluster['batches']} batches of eight jobs on {cluster['gpus']:,} H100 GPUs. Lines on the bars show the 95% "
        "sampling interval. The queue starts jobs as early as possible under the same limit. "
        f"[Method and limits]({DOCS_URL}/cluster.md)"
    )

with assumption_tab:
    st.subheader("Ignoring idle servers would more than double the claim")
    st.plotly_chart(build_assumption_chart(single), width="stretch")
    st.write(
        "Servers that stay on while a job is paused still draw about 23% of their training power. VoltEdge counts "
        "that energy by default, shown in green."
    )
    st.subheader("Scaled to real hardware")
    st.dataframe(
        pd.DataFrame(
            {
                "Cluster": [item["cluster"] for item in single["clusters"]],
                "GPUs": [item["gpu_count"] for item in single["clusters"]],
                "Load at the meter (kW)": [item["meter_kw"] for item in single["clusters"]],
                "Start immediately (USD)": [item["run_now_usd"] for item in single["clusters"]],
                "VoltEdge (USD)": [item["voltedge_usd"] for item in single["clusters"]],
                "Saved per job (USD)": [item["saved_usd"] for item in single["clusters"]],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Average 24-hour cost of a 6-hour job. The rows do not deliver equal amounts of computing. "
        f"[All results]({DOCS_URL}/backtest/results.md)"
    )
