"""Page: what VoltEdge does and what it saves."""

from __future__ import annotations

import streamlit as st

from dashboard.charts import build_monthly_chart, cluster_row, job_result
from dashboard.common import REPOSITORY_URL, load_results

single = load_results("summary.json")
cluster = load_results("cluster.json")
six_hours = job_result(single, single["chart_job_hours"])
capped = cluster_row(cluster, 75, "capping")
paused = cluster_row(cluster, 75, "pausing")

st.title("VoltEdge")
st.markdown(
    "#### Train AI models when electricity is cheap\n"
    "Electricity prices change every hour. VoltEdge finds the cheapest hours for AI training jobs that can "
    "wait, while meeting their deadlines and staying under a power limit."
)

first, second, third = st.columns(3)
first.metric(
    "One flexible 6-hour job", f"{six_hours['savings_pct']['voltedge']:.1f}% saved",
    delta="compared with starting immediately", delta_color="off", delta_arrow="off", border=True,
)
second.metric(
    f"{cluster['gpus']:,} GPUs under a power limit", f"{capped['savings_pct']:.1f}% saved",
    delta="compared with a simple queue", delta_color="off", delta_arrow="off", border=True,
)
third.metric(
    "Tested on real market prices", f"{single['price_hours']:,} hours",
    delta="California, December 2023 to November 2026", delta_color="off", delta_arrow="off", border=True,
)
st.caption(
    "Savings are on wholesale electricity over 24 hours, including idle servers, cooling, and restarts. "
    f"A 6-hour job submitted at 09:00 saves only {six_hours['by_submission_hour']['09']['voltedge']:.1f}%, because it "
    "already starts in the cheap solar hours."
)

st.subheader("Explore")
cards = (
    ("dashboard/single_job.py", "Schedule one job", ":material/schedule:",
     "Pick a GPU cluster, a job length, and a deadline. See which hours VoltEdge chooses and why."),
    ("dashboard/shared_cluster.py", "Run a shared cluster", ":material/dns:",
     "Eight jobs with priorities compete for limited power. Watch them pause, slow down, or give way."),
    ("dashboard/results.py", "Check the evidence", ":material/monitoring:",
     "Three years of real California prices, with the assumptions that change the result."),
)
for column, (page, label, icon, text) in zip(st.columns(3), cards):
    with column.container(border=True, height="stretch"):
        st.page_link(page, label=f"**{label}**", icon=icon)
        st.write(text)

st.subheader("What it costs to train, month by month")
st.plotly_chart(build_monthly_chart(six_hours), width="stretch")
st.caption("Average 24-hour electricity cost of a 6-hour job, per megawatt of load, on real California prices.")

st.subheader("How it works")
steps = (
    ("1. Read the grid", "Hourly prices and carbon intensity for the next 24 hours."),
    ("2. Model the hardware", "Node power, cooling, idle draw, restarts, and measured GPU power caps."),
    ("3. Optimize", "A mixed-integer program chooses when each job runs, pauses, or slows down."),
)
for column, (title, text) in zip(st.columns(3), steps):
    column.markdown(f"**{title}**  \n{text}")
st.markdown(
    f"With a tight power limit, slowing GPUs down beats only pausing them: {capped['savings_pct']:.1f}% saved instead "
    f"of {paused['savings_pct']:.1f}%. The code, tests, and sources are open on [GitHub]({REPOSITORY_URL})."
)
