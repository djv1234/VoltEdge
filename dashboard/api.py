"""Client for the VoltEdge API.

If ``VOLTEDGE_API_URL`` is empty, the API runs inside this process on a private
local port. One command is then enough to start VoltEdge, and hosts that allow
only one process can run it. The dashboard uses the same HTTP API either way.
"""

from __future__ import annotations

import os
import socket
import threading
import time
from datetime import datetime, timezone
from typing import Any

import requests
import streamlit as st

REQUEST_TIMEOUT_SECONDS = 90
STARTUP_TIMEOUT_SECONDS = 60


class BackendError(RuntimeError):
    """Raised when the API is unreachable or rejects a request."""



@st.cache_resource(show_spinner="Starting VoltEdge")
def _start_embedded_api() -> str:
    """Start the API once per process and return its address."""
    import uvicorn

    from main import app

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    threading.Thread(target=server.run, kwargs={"sockets": [listener]}, name="voltedge-api", daemon=True).start()
    deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
    while not server.started:
        if time.monotonic() > deadline:
            raise BackendError("The built-in VoltEdge API did not start.")
        time.sleep(0.05)
    return f"http://127.0.0.1:{listener.getsockname()[1]}"


def external_api_url() -> str:
    """The configured API address, or an empty string if the built-in API is used."""
    return os.getenv("VOLTEDGE_API_URL", "").strip().rstrip("/")


def horizon_key() -> str:
    """Changes every hour, so cached results never show an old window."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H")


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
    api_url = external_api_url() or _start_embedded_api()
    url = f"{api_url}{path}"
    try:
        response = requests.request(method, url, timeout=REQUEST_TIMEOUT_SECONDS, **kwargs)
    except requests.ConnectionError as exc:
        raise BackendError(
            f"Cannot reach the VoltEdge API at {api_url}. "
            "Start it with: python -m uvicorn main:app --port 8000, "
            "or clear VOLTEDGE_API_URL to use the built-in API."
        ) from exc
    except requests.Timeout as exc:
        raise BackendError(f"The VoltEdge API at {api_url} timed out.") from exc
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
def uses_simulation() -> bool:
    return _request("GET", "/health")["grid_source"] == "simulation"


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
