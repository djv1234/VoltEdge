"""Page: the model, its evidence, and its limits."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.common import DOCS_URL, REPOSITORY_URL

st.title("Method and limits")

st.subheader("The optimization")
st.write("For one job, VoltEdge chooses the hours to run and pays for idle power and every restart:")
st.latex(
    r"""
    \min \sum_t u_t P_{idle} + \sum_t run_t\, u_t (P_{active} - P_{idle})
    + \sum_t start_t\, u_{t-1} (P_{restart} - P_{idle})\, \tfrac{m}{60}
    """
)
st.write(
    "Here u is the hourly price of a kilowatt-hour, plus an optional carbon price, and m is the restart time in "
    "minutes. The shared cluster adds more jobs, GPU power caps, a node limit, a power limit, and strict priorities. "
    "CBC and HiGHS solve the mixed-integer programs, and tests compare them with brute force."
)

st.subheader("Where the numbers come from")
st.dataframe(
    pd.DataFrame(
        [
            ("Electricity prices", "CAISO day-ahead market, SP15 hub, 36 months", "Measured", "https://www.caiso.com"),
            ("H100 node, 10.2 kW", "NVIDIA rating, a maximum", "Published rating",
             "https://docs.nvidia.com/dgx-superpod/design-guides/dgx-superpod-data-center-design-h100/latest/planning.html"),
            ("Idle power, 23%", "One 8-GPU H100 server", "Measured", "https://arxiv.org/abs/2412.08602"),
            ("Power scales with nodes", "2 to 16 H100 nodes, extended to larger clusters", "Extrapolated",
             "https://arxiv.org/abs/2604.07345"),
            ("Restart power, 33%", "Read from a chart, up to 64 GPUs", "Approximate", "https://arxiv.org/abs/2604.07345"),
            ("Restart time, 17 minutes", "Middle of published times", "Project choice", f"{DOCS_URL}/restart-costs.md"),
            ("Speed under power caps", "Llama 3 8B on one 4-GPU node", "Measured", "https://arxiv.org/abs/2603.16164"),
            ("Example job mix", "Phoenix field trial. Hours and deadlines are examples", "Partly published",
             "https://arxiv.org/abs/2507.00909"),
        ],
        columns=["Input", "Basis", "Type", "Source"],
    ),
    hide_index=True,
    width="stretch",
    column_config={"Source": st.column_config.LinkColumn("Source", display_text="Open")},
)

st.subheader("What the results do not cover")
st.markdown(
    "1. **Retail bills.** Prices are wholesale. Delivery and demand charges are not included.\n"
    "2. **The value of GPU time.** Waiting or slowing down can cost more than the electricity it saves.\n"
    "3. **Marginal emissions.** Carbon intensity is the grid average.\n"
    "4. **Surprises.** All jobs are known at the start. Failures and new arrivals are not modeled.\n"
    "5. **Measured load.** Hardware ratings are maximums, so dollar amounts are on the high side."
)

st.subheader("Read more")
st.markdown(
    f"[Source code]({REPOSITORY_URL}) | [Backtest method]({DOCS_URL}/backtest.md) | "
    f"[Shared cluster]({DOCS_URL}/cluster.md) | [Hardware]({DOCS_URL}/hardware.md) | "
    f"[Restart costs]({DOCS_URL}/restart-costs.md) | [Decision log]({DOCS_URL}/decisions.md)"
)
