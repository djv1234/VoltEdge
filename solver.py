"""Schedule optimization engine for VoltEdge.

Problem statement
-----------------
Given hourly electricity prices and carbon intensities for a horizon of T hours,
choose binary decisions ``run_t`` (1 = the job runs during hour t) and
``start_t`` (1 = the job starts or resumes at hour t) to

    minimize    sum_t  u_t * P_idle                                  (constant)
              + sum_t  run_t * u_t * (P_active - P_idle)
              + sum_t  start_t * u_(t-1) * (P_restart - P_idle) * minutes / 60
    subject to  sum_t run_t == required_hours
                run_t == 0                      for every t >= deadline_hours
                start_t >= run_t - run_(t-1)    with run_(-1) = 0
                start_t <= run_t
                start_t <= 1 - run_(t-1)

where ``u_t`` is the cost of one kWh in hour t: the electricity price plus the
optional carbon price times the carbon intensity.

A restart runs during the last minutes of the paused hour before the job
resumes, so it is billed at that hour's price and takes no productive time. A
start in the first hour of the window is billed at the first hour's price.
Restart energy is billed at zero when the price is negative. Otherwise the solver
would earn money by pausing and restarting for no reason.

PuLP (CBC) solves the model. If CBC is unavailable or fails, an exact dynamic
program takes over. The backtest uses the same dynamic program, because it solves
many windows at once.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pulp

logger = logging.getLogger("voltedge.solver")

MAX_HORIZON_HOURS = 24


class ScheduleInputError(ValueError):
    """Raised when the solver receives malformed inputs."""


class InfeasibleScheduleError(ValueError):
    """Raised when no schedule can satisfy the job constraints."""


@dataclass(frozen=True)
class ScheduleEvaluation:
    """Totals over the whole window, including idle hours and restarts."""

    active_hours: int
    starts: int
    energy_kwh: float
    cost_usd: float
    carbon_kg: float
    idle_cost_usd: float
    restart_cost_usd: float


@dataclass(frozen=True)
class ScheduleResult:
    """Output of the optimizer, including the naive baseline for comparison."""

    mask: list[int]
    baseline_mask: list[int]
    optimized: ScheduleEvaluation
    baseline: ScheduleEvaluation
    objective_value: float
    solver_status: str

    @property
    def cost_savings_usd(self) -> float:
        return self.baseline.cost_usd - self.optimized.cost_usd

    @property
    def cost_savings_pct(self) -> float:
        if abs(self.baseline.cost_usd) < 1e-9:
            return 0.0
        return 100.0 * self.cost_savings_usd / abs(self.baseline.cost_usd)

    @property
    def carbon_avoided_kg(self) -> float:
        return self.baseline.carbon_kg - self.optimized.carbon_kg


def _validate_series(name: str, values: Sequence[float]) -> list[float]:
    try:
        series = [float(value) for value in values]
    except (TypeError, ValueError) as exc:
        raise ScheduleInputError(f"The {name} series must contain only numbers.") from exc
    if not series:
        raise ScheduleInputError(f"The {name} series is empty.")
    if any(not math.isfinite(value) for value in series):
        raise ScheduleInputError(f"The {name} series contains NaN or infinite values.")
    return series


def _validate_inputs(
    prices: Sequence[float],
    carbon: Sequence[float],
    required_hours: int,
    power_kw: float,
    deadline_hours: int | None,
    carbon_price_usd_per_tonne: float,
) -> tuple[list[float], list[float], int, int]:
    price_series = _validate_series("price", prices)
    carbon_series = _validate_series("carbon", carbon)
    if len(price_series) != len(carbon_series):
        raise ScheduleInputError(
            f"Price series has {len(price_series)} hours but carbon series has {len(carbon_series)}."
        )
    horizon = len(price_series)
    if horizon > MAX_HORIZON_HOURS:
        raise ScheduleInputError(
            f"The horizon covers {horizon} hours. The maximum is {MAX_HORIZON_HOURS}."
        )

    if isinstance(required_hours, bool) or not isinstance(required_hours, int):
        raise ScheduleInputError("Required compute hours must be a whole number.")
    if required_hours < 1:
        raise ScheduleInputError("Required compute hours must be at least 1.")

    if not isinstance(power_kw, (int, float)) or isinstance(power_kw, bool):
        raise ScheduleInputError("Power rating must be a number.")
    if not math.isfinite(power_kw) or power_kw <= 0:
        raise ScheduleInputError("Power rating must be a positive, finite number of kW.")

    if not math.isfinite(carbon_price_usd_per_tonne) or carbon_price_usd_per_tonne < 0:
        raise ScheduleInputError("Carbon price must be zero or a positive number.")

    deadline = horizon if deadline_hours is None else deadline_hours
    if isinstance(deadline, bool) or not isinstance(deadline, int):
        raise ScheduleInputError("Deadline must be a whole number of hours.")
    if deadline < 1 or deadline > horizon:
        raise ScheduleInputError(
            f"Deadline must fall between 1 and {horizon} hours. Received {deadline}."
        )

    if required_hours > deadline:
        raise InfeasibleScheduleError(
            f"The job needs {required_hours} compute hours but only {deadline} hours remain "
            f"before the deadline. Reduce the required hours or extend the deadline "
            f"(maximum {horizon} hours)."
        )
    return price_series, carbon_series, horizon, deadline


def _validate_power(power_kw: float, idle_kw: float, restart_kw: float, restart_minutes: float) -> None:
    if not all(math.isfinite(value) for value in (idle_kw, restart_kw, restart_minutes)):
        raise ScheduleInputError("Idle power, restart power, and restart minutes must be finite numbers.")
    if not 0 <= idle_kw <= power_kw:
        raise ScheduleInputError("Idle power must fall between zero and the training power.")
    if not 0 <= restart_minutes <= 60:
        raise ScheduleInputError("Restart time must fall between 0 and 60 minutes.")
    if restart_minutes > 0 and not idle_kw <= restart_kw <= power_kw:
        raise ScheduleInputError("Restart power must fall between the idle power and the training power.")


def hourly_costs(
    prices: Sequence[float],
    carbon: Sequence[float],
    power_kw: float,
    carbon_price_usd_per_tonne: float = 0.0,
) -> list[float]:
    """Return the objective coefficient (USD) of running the cluster in each hour."""
    power_mw = power_kw / 1000.0
    costs = []
    for price, intensity in zip(prices, carbon):
        energy_cost = power_mw * price
        # kW * 1 h * g/kWh = grams. Divide by 1e6 for tonnes.
        carbon_cost = carbon_price_usd_per_tonne * power_kw * intensity / 1_000_000.0
        costs.append(energy_cost + carbon_cost)
    return costs


def find_starts(mask: Sequence[int]) -> list[int]:
    """Hours in which the job starts or resumes."""
    return [hour for hour, flag in enumerate(mask) if flag and (hour == 0 or not mask[hour - 1])]


def evaluate_schedule(
    mask: Sequence[int],
    prices: Sequence[float],
    carbon: Sequence[float],
    power_kw: float,
    idle_kw: float = 0.0,
    restart_kw: float = 0.0,
    restart_minutes: float = 0.0,
) -> ScheduleEvaluation:
    """Compute energy, electricity cost, and emissions for a binary mask."""
    if not (len(mask) == len(prices) == len(carbon)):
        raise ScheduleInputError("Mask, price, and carbon series must have the same length.")
    starts = find_starts(mask)
    run_kwh = [power_kw if flag else 0.0 for flag in mask]
    idle_kwh = [0.0 if flag else idle_kw for flag in mask]
    restart_kwh = [0.0] * len(mask)
    if restart_minutes > 0:
        # The restart replaces idle time at the end of the previous hour.
        for hour in starts:
            restart_kwh[max(hour - 1, 0)] += (restart_kw - idle_kw) * restart_minutes / 60.0
    total_kwh = [sum(parts) for parts in zip(run_kwh, idle_kwh, restart_kwh)]
    # Wasted energy earns nothing when prices are negative.
    restart_cost = sum(kwh * max(price, 0.0) for kwh, price in zip(restart_kwh, prices)) / 1000.0

    def cost(energy: Sequence[float]) -> float:
        return sum(kwh * price for kwh, price in zip(energy, prices)) / 1000.0

    return ScheduleEvaluation(
        active_hours=int(sum(mask)),
        starts=len(starts),
        energy_kwh=sum(total_kwh),
        cost_usd=cost(run_kwh) + cost(idle_kwh) + restart_cost,
        carbon_kg=sum(kwh * intensity for kwh, intensity in zip(total_kwh, carbon)) / 1000.0,
        idle_cost_usd=cost(idle_kwh),
        restart_cost_usd=restart_cost,
    )


def build_baseline_mask(required_hours: int, horizon: int) -> list[int]:
    """The naive schedule: start now and run without pausing until the job is done."""
    return [1 if hour < required_hours else 0 for hour in range(horizon)]


def solve_dynamic_program(
    run_costs: np.ndarray, start_costs: np.ndarray, required_hours: int, deadline: int
) -> np.ndarray:
    """Solve many independent windows exactly. Both inputs have shape (windows, hours).

    The state after each hour is the number of hours already run and whether the
    job is running. Returns binary masks with the same shape as the inputs.
    """
    run_costs = np.asarray(run_costs, dtype=float)
    start_costs = np.asarray(start_costs, dtype=float)
    windows, horizon = run_costs.shape
    paused = np.full((windows, required_hours + 1), np.inf)
    paused[:, 0] = 0.0
    running = np.full_like(paused, np.inf)
    paused_came_from_running = np.zeros((horizon, windows, required_hours + 1), dtype=bool)
    running_came_from_running = np.zeros_like(paused_came_from_running)

    for hour in range(horizon):
        next_running = np.full_like(running, np.inf)
        if hour < deadline:
            resumed = paused[:, :-1] + start_costs[:, hour, None]
            continues = running[:, :-1] <= resumed
            running_came_from_running[hour, :, 1:] = continues
            next_running[:, 1:] = np.where(continues, running[:, :-1], resumed) + run_costs[:, hour, None]
        paused_came_from_running[hour] = running < paused
        paused = np.minimum(paused, running)
        running = next_running

    masks = np.zeros((windows, horizon), dtype=np.int8)
    rows = np.arange(windows)
    done = np.full(windows, required_hours)
    is_running = running[:, required_hours] < paused[:, required_hours]
    for hour in range(horizon - 1, -1, -1):
        masks[:, hour] = is_running
        before = np.where(
            is_running, running_came_from_running[hour, rows, done], paused_came_from_running[hour, rows, done]
        )
        done = done - is_running
        is_running = before
    return masks


def _solve_milp(
    run_costs: Sequence[float], start_costs: Sequence[float], required_hours: int, deadline: int
) -> list[int]:
    """Solve the binary program with PuLP and CBC. Raise if no optimum is proven."""
    horizon = len(run_costs)
    problem = pulp.LpProblem("voltedge_training_schedule", pulp.LpMinimize)
    run = [pulp.LpVariable(f"run_{hour}", cat=pulp.LpBinary) for hour in range(horizon)]
    start = [pulp.LpVariable(f"start_{hour}", cat=pulp.LpBinary) for hour in range(horizon)]

    problem += (
        pulp.lpSum(run_costs[hour] * run[hour] + start_costs[hour] * start[hour] for hour in range(horizon)),
        "total_cost",
    )
    problem += pulp.lpSum(run) == required_hours, "required_compute_hours"
    for hour in range(horizon):
        previous = run[hour - 1] if hour > 0 else 0
        problem += start[hour] >= run[hour] - previous, f"start_when_resuming_{hour}"
        problem += start[hour] <= run[hour], f"start_only_when_running_{hour}"
        problem += start[hour] <= 1 - previous, f"start_only_after_pause_{hour}"
    for hour in range(deadline, horizon):
        problem += run[hour] == 0, f"after_deadline_{hour}"

    problem.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=10))
    status = pulp.LpStatus[problem.status]
    if status != "Optimal":
        raise RuntimeError(f"CBC finished with status '{status}'.")

    mask = []
    for variable in run:
        value = variable.value()
        mask.append(1 if value is not None and value > 0.5 else 0)
    if sum(mask) != required_hours or any(mask[hour] for hour in range(deadline, horizon)):
        raise RuntimeError("CBC returned a mask that violates the constraints.")
    return mask


def optimize_schedule(
    prices: Sequence[float],
    carbon: Sequence[float],
    required_hours: int,
    power_kw: float,
    deadline_hours: int | None = None,
    carbon_price_usd_per_tonne: float = 0.0,
    idle_kw: float = 0.0,
    restart_kw: float = 0.0,
    restart_minutes: float = 0.0,
) -> ScheduleResult:
    """Find the cheapest set of hours in which to run the training job.

    Args:
        prices: Hourly LMP in USD/MWh. Index 0 is the current hour.
        carbon: Hourly carbon intensity in gCO2/kWh, aligned with ``prices``.
        required_hours: Exact number of compute hours the job needs.
        power_kw: Load at the meter while the job runs, including cooling.
        deadline_hours: The job must finish within this many hours from now.
            Defaults to the full horizon.
        carbon_price_usd_per_tonne: Optional internal carbon price. Zero keeps
            the objective purely on electricity cost.
        idle_kw: Load at the meter in every hour of the window when the job is
            not running, before and after the job as well as during pauses.
        restart_kw: Load at the meter while the job starts or resumes.
        restart_minutes: Length of one start. Zero makes pausing free.

    Raises:
        ScheduleInputError: The inputs are malformed.
        InfeasibleScheduleError: The job cannot fit before the deadline.
    """
    price_series, carbon_series, horizon, deadline = _validate_inputs(
        prices, carbon, required_hours, power_kw, deadline_hours, carbon_price_usd_per_tonne
    )
    _validate_power(power_kw, idle_kw, restart_kw, restart_minutes)
    run_costs = hourly_costs(price_series, carbon_series, power_kw - idle_kw, carbon_price_usd_per_tonne)
    restart_kwh = (restart_kw - idle_kw) * restart_minutes / 60.0 if restart_minutes > 0 else 0.0
    restart_prices = [max(price, 0.0) for price in price_series]
    unit_costs = hourly_costs(restart_prices, carbon_series, 1.0, carbon_price_usd_per_tonne)
    start_costs = [restart_kwh * unit_costs[max(hour - 1, 0)] for hour in range(horizon)]

    try:
        mask = _solve_milp(run_costs, start_costs, required_hours, deadline)
        solver_status = "optimal"
    except Exception as exc:
        logger.warning("MILP solve failed (%s). Using the exact dynamic program.", exc)
        mask = solve_dynamic_program([run_costs], [start_costs], required_hours, deadline)[0].tolist()
        solver_status = "optimal_dynamic_program_fallback"

    baseline_mask = build_baseline_mask(required_hours, horizon)
    power = (power_kw, idle_kw, restart_kw, restart_minutes)
    optimized = evaluate_schedule(mask, price_series, carbon_series, *power)
    return ScheduleResult(
        mask=mask,
        baseline_mask=baseline_mask,
        optimized=optimized,
        baseline=evaluate_schedule(baseline_mask, price_series, carbon_series, *power),
        objective_value=optimized.cost_usd + carbon_price_usd_per_tonne * optimized.carbon_kg / 1000.0,
        solver_status=solver_status,
    )
