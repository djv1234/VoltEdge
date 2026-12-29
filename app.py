"""VoltEdge dashboard.

Run locally with:

    python -m streamlit run app.py
"""

from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from dashboard.common import REPOSITORY_URL  # noqa: E402

st.set_page_config(
    page_title="VoltEdge",
    page_icon=":zap:",
    layout="wide",
    menu_items={"Get help": f"{REPOSITORY_URL}/issues", "About": f"VoltEdge is open source: {REPOSITORY_URL}"},
)
page = st.navigation(
    [
        st.Page("dashboard/overview.py", title="Overview", icon=":material/bolt:", default=True),
        st.Page("dashboard/single_job.py", title="One job", icon=":material/schedule:"),
        st.Page("dashboard/shared_cluster.py", title="Shared cluster", icon=":material/dns:"),
        st.Page("dashboard/results.py", title="Results on real prices", icon=":material/monitoring:"),
        st.Page("dashboard/method.py", title="Method and limits", icon=":material/menu_book:"),
    ],
    position="top",
)
page.run()
