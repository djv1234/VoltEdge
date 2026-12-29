"""Schedule several training jobs on one cluster under a shared power limit.

For job j, hour t, and speed mode m (full speed or a GPU power cap), the binary
``x[j,t,m]`` states that the job runs in that mode and ``start[j,t]`` that it
starts or resumes. ``run[j,t]`` is the sum of ``x[j,t,m]`` over the modes.

    minimize    electricity (and optional carbon) cost of the whole cluster
    subject to  run[j,t] <= 1
                sum_t,m speed[m] * x[j,t,m] + unfinished[j] >= hours[j]
                run[j,t] == 0                              from the deadline on
                nodes running or starting <= nodes in the cluster
                cluster load, including idle nodes and starts <= power limit

If everything can finish on time, one solve finds the cheapest schedule. If not,
priorities are strict: unfinished node-hours are minimized for high priority,
then medium, then low, and only then is cost minimized.

As in ``solver.py``, a start happens at the end of the previous hour. It
therefore reserves the job's nodes and counts toward the power limit in that
hour. A start in the first hour is assumed to have happened just before it.

A job never runs longer than it needs to. Without that rule, negative prices
would pay the solver to keep finished jobs running.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from typing import Sequence

import highspy
import pulp

from hardware import HARDWARE, PowerCap
from solver import ScheduleInputError, _validate_series, find_starts

logger = logging.getLogger("voltedge.cluster")

PRIORITIES = ("high", "medium", "low")
DEFAULT_POWER_LIMIT_PCT = 75.0
MAX_JOBS = 20
FULL_SPEED = "full"
RELATIVE_GAP = 0.005
SOLVE_SECONDS = 5.0
_TOLERANCE = 1e-4


@dataclass(frozen=True)
class Job:
    """One training or inference job. ``hours`` is the run time at full speed."""

    name: str
    nodes: int
    hours: int
    deadline_hours: int = 24
    priority: str = "medium"
    # An inflexible job starts now and cannot be paused or capped.
    flexible: bool = True


@dataclass(frozen=True)
class Mode:
    """An operating point: node power and speed as shares of full speed."""

    name: str
    power: float
    speed: float


@dataclass(frozen=True)
class ClusterSpec:
    """The shared cluster. Power values are at the meter."""

    nodes: int
    node_kw: float
    power_limit_kw: float
    idle_share: float
    restart_share: float
    restart_minutes: float
    modes: tuple[Mode, ...] = (Mode(FULL_SPEED, 1.0, 1.0),)

    @property
    def full_load_kw(self) -> float:
        return self.nodes * self.node_kw


@dataclass(frozen=True)
class JobPlan:
    """Chosen mode name per hour. ``None`` means the job is not running."""

    job: Job
    modes: list[str | None]
    unfinished_hours: float

    @property
    def starts(self) -> int:
        return len(find_starts([mode is not None for mode in self.modes]))

    @property
    def finish_hour(self) -> int | None:
        """Hours from now until the job completes, or None if it does not."""
        if self.unfinished_hours > _TOLERANCE:
            return None
        return max(hour for hour, mode in enumerate(self.modes) if mode is not None) + 1


@dataclass(frozen=True)
class ClusterPlan:
    """A full schedule and its totals for the whole window."""

    jobs: list[JobPlan]
    load_kw: list[float]  # hourly average
    peak_kw: float
    energy_kwh: float
    cost_usd: float
    carbon_kg: float
    solver_status: str = "rule"
    # Largest possible distance from the best cost. None if unknown.
    optimality_gap_usd: float | None = None

    @property
    def unfinished_node_hours(self) -> dict[str, float]:
        return {
            level: sum(p.unfinished_hours * p.job.nodes for p in self.jobs if p.job.priority == level)
            for level in PRIORITIES
        }


def build_modes(hardware: str, power_capping: bool) -> tuple[Mode, ...]:
    """Full speed, plus one mode per measured GPU power cap."""
    full = Mode(FULL_SPEED, 1.0, 1.0)
    profile = HARDWARE[hardware]
    if not power_capping:
        return (full,)
    if not profile.power_caps:
        raise ScheduleInputError(f"No power cap measurements are available for {profile.name}.")

    def mode(cap: PowerCap) -> Mode:
        return Mode(f"{cap.watts} W", profile.capped_power_share(cap), cap.speed)

    return (full, *(mode(cap) for cap in profile.power_caps))


# Ensemble 4 in Table 1 of https://arxiv.org/abs/2507.00909, a 32-node field trial.
# Names, node counts, and flexibility tiers are from the paper. Hours and
# deadlines are illustrative, because the paper does not list them.
# Tiers map to priorities: Flex 0 is high and inflexible, 2 is medium, 3 is low.
_PHOENIX_NODES = 32
_PHOENIX_JOBS = (
    Job("MPT 13B training", 6, 12, 24, "low"),
    Job("MPT 7B training", 6, 10, 24, "low"),
    Job("LLaMA 8B fine-tune A", 4, 6, 12, "medium"),
    Job("LLaMA 8B fine-tune B", 4, 8, 24, "low"),
    Job("LLaMA 8B inference A", 2, 24, 24, "high", flexible=False),
    Job("LLaMA 8B inference B", 2, 24, 24, "high", flexible=False),
    Job("LLaMA 8B fine-tune C", 4, 5, 24, "low"),
    Job("LLaMA 8B fine-tune D", 4, 6, 18, "medium"),
)


def example_jobs(nodes: int) -> list[Job]:
    """The published 32-node job mix, scaled to fill a cluster of any size."""
    if nodes < _PHOENIX_NODES:
        raise ScheduleInputError(f"The example job mix needs at least {_PHOENIX_NODES} nodes.")
    return [
        Job(job.name, job.nodes * nodes // _PHOENIX_NODES, job.hours, job.deadline_hours, job.priority, job.flexible)
        for job in _PHOENIX_JOBS
    ]


def _validate(jobs: Sequence[Job], spec: ClusterSpec, horizon: int) -> None:
    if not 1 <= len(jobs) <= MAX_JOBS:
        raise ScheduleInputError(f"The cluster needs between 1 and {MAX_JOBS} jobs.")
    if len({job.name for job in jobs}) != len(jobs):
        raise ScheduleInputError("Every job needs a different name.")
    for job in jobs:
        if job.priority not in PRIORITIES:
            raise ScheduleInputError(f"{job.name}: priority must be one of {', '.join(PRIORITIES)}.")
        if not 1 <= job.nodes <= spec.nodes:
            raise ScheduleInputError(f"{job.name}: nodes must fall between 1 and {spec.nodes}.")
        if not 1 <= job.hours <= job.deadline_hours <= horizon:
            raise ScheduleInputError(
                f"{job.name}: hours must be at least 1, no more than the deadline, and the deadline "
                f"must fall within {horizon} hours."
            )
    if not all(math.isfinite(v) for v in (spec.power_limit_kw, spec.idle_share, spec.restart_share, spec.node_kw)):
        raise ScheduleInputError("Power settings must be finite numbers.")
    if not 0 <= spec.idle_share <= min(mode.power for mode in spec.modes):
        raise ScheduleInputError("Idle power must not exceed the power of a running node.")
    if not 0 <= spec.restart_minutes <= 60:
        raise ScheduleInputError("Restart time must fall between 0 and 60 minutes.")
    if spec.restart_minutes > 0 and not spec.idle_share <= spec.restart_share <= 1:
        raise ScheduleInputError("Restart power must fall between the idle power and the training power.")
    if spec.power_limit_kw < spec.idle_share * spec.full_load_kw:
        raise ScheduleInputError("The power limit is lower than the load of the idle cluster.")


def evaluate_plan(
    jobs: Sequence[Job],
    modes: Sequence[Sequence[str | None]],
    spec: ClusterSpec,
    prices: Sequence[float],
    carbon: Sequence[float],
    solver_status: str = "rule",
) -> ClusterPlan:
    """Bill a schedule and measure its load, independently of the optimizer."""
    by_name = {mode.name: mode for mode in spec.modes}
    horizon = len(prices)
    idle_kw = spec.idle_share * spec.full_load_kw
    steady = [idle_kw] * horizon
    peak = [idle_kw] * horizon
    restart_kwh = [0.0] * horizon
    earlier_kwh = 0.0  # starts just before the window, billed at the first hour's price
    plans = []
    for job, chosen in zip(jobs, modes):
        job_kw = job.nodes * spec.node_kw
        work = 0.0
        for hour, name in enumerate(chosen):
            if name is not None:
                steady[hour] += (by_name[name].power - spec.idle_share) * job_kw
                peak[hour] += (by_name[name].power - spec.idle_share) * job_kw
                work += by_name[name].speed
        if spec.restart_minutes > 0:
            extra_kw = (spec.restart_share - spec.idle_share) * job_kw
            for hour in find_starts([name is not None for name in chosen]):
                restart_kwh[max(hour - 1, 0)] += extra_kw * spec.restart_minutes / 60.0
                if hour > 0:
                    peak[hour - 1] += extra_kw
                else:
                    earlier_kwh += extra_kw * spec.restart_minutes / 60.0
        plans.append(JobPlan(job, list(chosen), max(job.hours - work, 0.0)))
    energy = [kwh + extra for kwh, extra in zip(steady, restart_kwh)]
    # As in solver.py, restart energy earns nothing when prices are negative.
    cost = sum(k * p + r * max(p, 0.0) for k, r, p in zip(steady, restart_kwh, prices)) / 1000.0
    return ClusterPlan(
        jobs=plans,
        load_kw=[energy[0] - earlier_kwh, *energy[1:]],
        peak_kw=max(peak),
        energy_kwh=sum(energy),
        cost_usd=cost,
        carbon_kg=sum(k * c for k, c in zip(energy, carbon)) / 1000.0,
        solver_status=solver_status,
    )


def baseline_modes(jobs: Sequence[Job], spec: ClusterSpec, horizon: int) -> list[list[str | None]]:
    """Start every job as early as the limits allow, in priority order, without pausing.

    This is a plain queue: no prices, no caps. If a job cannot finish on time, it
    runs for as long as it can before its deadline.
    """
    nodes = [0] * horizon
    load = [spec.idle_share * spec.full_load_kw] * horizon
    chosen: list[list[str | None]] = [[None] * horizon for _ in jobs]
    order = sorted(range(len(jobs)), key=lambda index: PRIORITIES.index(jobs[index].priority))
    restart_kw = spec.restart_share - spec.idle_share if spec.restart_minutes > 0 else 0.0

    def needs(job: Job, begin: int, length: int) -> list[tuple[int, float]]:
        job_kw = job.nodes * spec.node_kw
        hours = [(hour, (1.0 - spec.idle_share) * job_kw) for hour in range(begin, begin + length)]
        if begin > 0 and spec.restart_minutes > 0:
            hours.append((begin - 1, restart_kw * job_kw))
        return hours

    def place(index: int) -> None:
        job = jobs[index]
        for length in range(job.hours, 0, -1):
            begins = range(job.deadline_hours - length + 1) if job.flexible else range(1)
            for begin in begins:
                hours = needs(job, begin, length)
                if all(
                    nodes[hour] + job.nodes <= spec.nodes and load[hour] + kw <= spec.power_limit_kw * (1 + 1e-9)
                    for hour, kw in hours
                ):
                    for hour, kw in hours:
                        nodes[hour] += job.nodes
                        load[hour] += kw
                    for hour in range(begin, begin + length):
                        chosen[index][hour] = FULL_SPEED
                    return

    for index in order:
        place(index)
    return chosen


class _WarmStartedHiGHS(pulp.HiGHS):
    """PuLP's HiGHS interface, starting from the variables' current values."""

    def callSolver(self, lp):
        values = [0.0] * lp.solverModel.getNumCol()
        for variable in lp.variables():
            values[variable.index] = variable.varValue or 0.0
        solution = highspy.HighsSolution()
        solution.col_value = values
        lp.solverModel.setSolution(solution)
        lp.solverModel.run()


class _Model:
    """The mixed-integer program. ``solve`` can be called with changing objectives."""

    def __init__(self, jobs: Sequence[Job], spec: ClusterSpec, unit_cost, restart_cost, allow_unfinished: bool):
        horizon = len(unit_cost)
        self.jobs, self.spec, self.horizon = jobs, spec, horizon
        self.problem = pulp.LpProblem("voltedge_cluster", pulp.LpMinimize)
        self.x: dict[tuple[int, int, int], pulp.LpVariable] = {}
        self.starts: dict[tuple[int, int], pulp.LpVariable] = {}
        self.used: dict[tuple[int, int], pulp.LpVariable] = {}
        self.unfinished: dict[int, pulp.LpVariable] = {}
        limit_kw = spec.power_limit_kw - spec.idle_share * spec.full_load_kw
        load = [[] for _ in range(horizon)]
        busy = [[] for _ in range(horizon)]
        cost = []
        restarts = spec.restart_minutes > 0

        for j, job in enumerate(jobs):
            job_kw = job.nodes * spec.node_kw
            allowed = range(len(spec.modes)) if job.flexible else (0,)
            run = []
            work = []
            for t in range(horizon):
                if t >= job.deadline_hours:
                    run.append(0)
                    continue
                choices = []
                for m in allowed:
                    mode = spec.modes[m]
                    variable = pulp.LpVariable(f"x_{j}_{t}_{m}", cat=pulp.LpBinary)
                    self.x[j, t, m] = variable
                    choices.append(variable)
                    extra = (mode.power - spec.idle_share) * job_kw
                    load[t].append(extra * variable)
                    cost.append(extra * unit_cost[t] * variable)
                    work.append(mode.speed * variable)
                run.append(pulp.lpSum(choices))
                busy[t].append(job.nodes * run[t])
                if len(choices) > 1:
                    self.problem += run[t] <= 1

            total = pulp.lpSum(work)
            if allow_unfinished:
                self.unfinished[j] = pulp.LpVariable(f"unfinished_{j}", 0, job.hours)
                self.problem += total + self.unfinished[j] >= job.hours
            else:
                self.problem += total >= job.hours
            # Every hour must be needed: dropping one in any used mode leaves the job incomplete.
            slowest = {m: spec.modes[m].speed for m in allowed}
            if len(slowest) == 1:
                self.problem += total <= job.hours
            else:
                self.problem += total <= job.hours + 1 - _TOLERANCE
                for m, speed in slowest.items():
                    if m == 0:
                        continue
                    used = pulp.LpVariable(f"used_{j}_{m}", cat=pulp.LpBinary)
                    self.used[j, m] = used
                    for t in range(job.deadline_hours):
                        self.problem += self.x[j, t, m] <= used
                    self.problem += total <= job.hours + speed - _TOLERANCE + (1 - speed) * (1 - used)

            for t in range(job.deadline_hours):
                previous = run[t - 1] if t > 0 else 0
                if not job.flexible:
                    if t > 0:
                        self.problem += run[t] <= previous
                    if t > 0 or not restarts:
                        continue
                if not restarts:
                    continue
                start = pulp.LpVariable(f"start_{j}_{t}", cat=pulp.LpBinary)
                self.starts[j, t] = start
                self.problem += start >= run[t] - previous
                self.problem += start <= run[t]
                self.problem += start <= 1 - previous
                extra = (spec.restart_share - spec.idle_share) * job_kw
                before = max(t - 1, 0)
                cost.append(extra * spec.restart_minutes / 60.0 * restart_cost[before] * start)
                if t > 0:
                    load[before].append(extra * start)
                    busy[before].append(job.nodes * start)

        for t in range(horizon):
            self.problem += pulp.lpSum(load[t]) <= limit_kw
            self.problem += pulp.lpSum(busy[t]) <= spec.nodes
        self.cost = pulp.lpSum(cost)

    def begin_from(self, chosen: Sequence[Sequence[str | None]]) -> None:
        """Load a feasible schedule, so the solver always has something to improve."""
        speeds = {mode.name: mode.speed for mode in self.spec.modes}
        names = [mode.name for mode in self.spec.modes]
        for (j, t, m), variable in self.x.items():
            variable.setInitialValue(int(chosen[j][t] == names[m]))
        for (j, t), variable in self.starts.items():
            variable.setInitialValue(int(chosen[j][t] is not None and (t == 0 or chosen[j][t - 1] is None)))
        for (j, m), variable in self.used.items():
            variable.setInitialValue(int(names[m] in chosen[j]))
        for j, variable in self.unfinished.items():
            work = sum(speeds[name] for name in chosen[j] if name is not None)
            variable.setInitialValue(max(self.jobs[j].hours - work, 0.0))

    def solve(self, objective, seconds: float) -> bool | None:
        """Return True if solved, False if stopped early with a schedule, None if infeasible."""
        problem = self.problem
        problem.setObjective(objective)
        self.gap_usd = None
        try:
            problem.solve(_WarmStartedHiGHS(msg=False, timeLimit=seconds, gapRel=RELATIVE_GAP, threads=1))
            gap = problem.solverModel.getInfo().mip_gap
            self.gap_usd = gap * abs(pulp.value(objective)) if math.isfinite(gap) else None
        except Exception as exc:  # HiGHS failed, for example on an unsupported system
            logger.warning("HiGHS solve failed (%s). Using CBC.", exc)
            problem.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=seconds, gapRel=RELATIVE_GAP))
        if problem.sol_status == pulp.LpSolutionOptimal:
            return True
        if problem.sol_status == pulp.LpSolutionIntegerFeasible:
            return False
        if problem.status == pulp.LpStatusInfeasible:
            return None
        raise RuntimeError(f"The solver finished with status '{pulp.LpStatus[problem.status]}'.")

    def read(self) -> list[list[str | None]]:
        chosen: list[list[str | None]] = [[None] * self.horizon for _ in self.jobs]
        for (j, t, m), variable in self.x.items():
            if (variable.value() or 0) > 0.5:
                chosen[j][t] = self.spec.modes[m].name
        return chosen


def _solve(jobs, spec, prices, carbon, unit_cost, restart_cost, seconds, start: ClusterPlan) -> ClusterPlan:
    """Improve on ``start``, which must be a feasible plan for ``spec``."""
    chosen = [plan.modes for plan in start.jobs]
    start_finishes = sum(start.unfinished_node_hours.values()) < _TOLERANCE
    proven: bool | None = None
    # When caps are allowed and the uncapped plan falls short, proving that nothing
    # fits can take long, so go straight to minimizing unfinished work.
    if start_finishes or len(spec.modes) == 1:
        model = _Model(jobs, spec, unit_cost, restart_cost, allow_unfinished=False)
        if start_finishes:
            model.begin_from(chosen)
        try:
            proven = model.solve(model.cost, seconds)
        except RuntimeError:
            if start_finishes:
                raise
    if proven is None:
        model = _Model(jobs, spec, unit_cost, restart_cost, allow_unfinished=True)
        model.begin_from(chosen)
        proven = True
        for level in PRIORITIES:
            members = [j for j, job in enumerate(jobs) if job.priority == level]
            if not members:
                continue
            missed = pulp.lpSum(jobs[j].nodes * model.unfinished[j] for j in members)
            proven = model.solve(missed, seconds) is True and proven
            model.problem += missed <= pulp.value(missed) + _TOLERANCE
        proven = model.solve(model.cost, seconds) is True and proven
    plan = evaluate_plan(jobs, model.read(), spec, prices, carbon, "optimal" if proven else "time_limit")
    return replace(plan, optimality_gap_usd=model.gap_usd)


def optimize_cluster(
    jobs: Sequence[Job],
    spec: ClusterSpec,
    prices: Sequence[float],
    carbon: Sequence[float],
    carbon_price_usd_per_tonne: float = 0.0,
    seconds: float = SOLVE_SECONDS,
) -> ClusterPlan:
    """Find the cheapest schedule for all jobs, respecting strict priorities.

    ``solver_status`` is "optimal" when every solve ended within 0.5% of the
    proven best value, and "time_limit" when one stopped early. ``seconds``
    limits each solve, and a crowded cluster needs up to one per priority more.
    """
    price_series, carbon_series = _validate_series("price", prices), _validate_series("carbon", carbon)
    if len(price_series) != len(carbon_series):
        raise ScheduleInputError("Price and carbon series must have the same length.")
    if not math.isfinite(carbon_price_usd_per_tonne) or carbon_price_usd_per_tonne < 0:
        raise ScheduleInputError("Carbon price must be zero or a positive number.")
    _validate(jobs, spec, len(price_series))
    # USD per kWh. Grams per kWh times USD per tonne is 1e-6 USD per kWh.
    adder = [c * carbon_price_usd_per_tonne * 1e-6 for c in carbon_series]
    unit_cost = [p / 1000.0 + a for p, a in zip(price_series, adder)]
    restart_cost = [max(p, 0.0) / 1000.0 + a for p, a in zip(price_series, adder)]
    series = (price_series, carbon_series, unit_cost, restart_cost, seconds)

    queue_modes = baseline_modes(jobs, spec, len(price_series))
    queue = evaluate_plan(jobs, queue_modes, spec, price_series, carbon_series)
    uncapped = _solve(jobs, replace(spec, modes=spec.modes[:1]), *series, start=queue)
    if len(spec.modes) == 1:
        return uncapped
    return _solve(jobs, spec, *series, start=uncapped)
