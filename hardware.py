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
CLUSTER_UNIT_PRESETS = (128, 256, 512)
DEFAULT_CLUSTER_UNITS = 512
# Shares of full training power, and minutes per start. See docs/restart-costs.md.
DEFAULT_IDLE_POWER_PCT = 23.0
DEFAULT_RESTART_POWER_PCT = 33.0
DEFAULT_RESTART_MINUTES = 17.0


class HardwareError(ValueError):
    """Raised when a cluster description is unknown or not physical."""


@dataclass(frozen=True)
class PowerCap:
    """A GPU power limit and its measured training speed relative to no cap."""

    watts: int
    speed: float


@dataclass(frozen=True)
class HardwareProfile:
    """Rated power of one schedulable unit: a server node or a full rack."""

    code: str
    name: str
    unit: str
    gpus_per_unit: int
    it_kw_per_unit: float
    default_pue: float
    gpu_watts: int | None = None
    # Empty when no published training measurement was found.
    power_caps: tuple[PowerCap, ...] = ()

    def capped_power_share(self, cap: PowerCap) -> float:
        """Node power under a cap, as a share of rated power.

        Only the GPUs slow down. Everything else in the node keeps its full rating.
        """
        if self.gpu_watts is None:
            raise HardwareError(f"No GPU power rating is recorded for {self.name}.")
        saved_kw = self.gpus_per_unit * (self.gpu_watts - cap.watts) / 1000.0
        return 1.0 - saved_kw / self.it_kw_per_unit


# Llama 3 8B pre-training, tokens per second per GPU, from Table 4 of
# https://arxiv.org/abs/2603.16164. Speeds are relative to the 700 W result.
_H100_CAPS = (PowerCap(500, 27705.3 / 30271.0), PowerCap(400, 24853.4 / 30271.0))
_H200_CAPS = (PowerCap(500, 28338.8 / 34107.2), PowerCap(400, 22285.7 / 34107.2))

HARDWARE: dict[str, HardwareProfile] = {
    profile.code: profile
    for profile in (
        HardwareProfile("H100", "DGX/HGX H100 (8 GPUs)", "node", 8, 10.2, 1.35, 700, _H100_CAPS),
        HardwareProfile("H200", "DGX/HGX H200 (8 GPUs)", "node", 8, 10.2, 1.35, 700, _H200_CAPS),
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
