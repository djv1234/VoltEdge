"""Hardware profiles that turn a GPU count into electrical load at the meter.

    IT power    = units * rated power per unit
    meter power = IT power * PUE

Power scales linearly with the number of units. The NLR study cited in
docs/hardware.md measured that for 2 to 16 nodes. Ratings are manufacturer
maximums, so they overstate the average draw of most training jobs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

DEFAULT_HARDWARE = "H100"
DEFAULT_UNITS = 32
# Shares of full training power, and minutes per start. See docs/restart-costs.md.
DEFAULT_IDLE_POWER_PCT = 23.0
DEFAULT_RESTART_POWER_PCT = 33.0
DEFAULT_RESTART_MINUTES = 17.0


class HardwareError(ValueError):
    """Raised when a cluster description is unknown or not physical."""


@dataclass(frozen=True)
class HardwareProfile:
    """Rated power of one schedulable unit: a server node or a full rack."""

    code: str
    name: str
    unit: str
    gpus_per_unit: int
    it_kw_per_unit: float
    default_pue: float


HARDWARE: dict[str, HardwareProfile] = {
    profile.code: profile
    for profile in (
        HardwareProfile("H100", "DGX/HGX H100 or H200 (8 GPUs)", "node", 8, 10.2, 1.35),
        HardwareProfile("B200", "DGX/HGX B200 (8 GPUs)", "node", 8, 14.3, 1.35),
        HardwareProfile("GB200_NVL72", "GB200 NVL72 (72 GPUs)", "rack", 72, 120.0, 1.15),
        HardwareProfile("GB300_NVL72", "GB300 NVL72 (72 GPUs)", "rack", 72, 135.0, 1.15),
    )
}


@dataclass(frozen=True)
class Cluster:
    """A sized cluster. ``meter_kw`` is the facility load while the job runs."""

    hardware: str | None
    name: str
    units: int | None
    gpu_count: int | None
    it_kw: float | None
    pue: float | None
    meter_kw: float


def build_cluster(hardware: str = DEFAULT_HARDWARE, units: int = DEFAULT_UNITS, pue: float | None = None) -> Cluster:
    """Size a cluster from a hardware profile and a number of nodes or racks."""
    code = (hardware or "").strip().upper()
    if code not in HARDWARE:
        raise HardwareError(f"Unknown hardware '{hardware}'. Supported: {', '.join(HARDWARE)}.")
    profile = HARDWARE[code]
    if units < 1:
        raise HardwareError("The cluster needs at least one unit.")
    ratio = profile.default_pue if pue is None else pue
    if not math.isfinite(ratio) or ratio < 1.0:
        raise HardwareError("PUE must be 1.0 or higher.")
    it_kw = units * profile.it_kw_per_unit
    return Cluster(code, profile.name, units, units * profile.gpus_per_unit, it_kw, ratio, it_kw * ratio)


def custom_cluster(meter_kw: float) -> Cluster:
    """A cluster described only by its load at the meter."""
    return Cluster(None, "Custom load", None, None, None, None, meter_kw)
