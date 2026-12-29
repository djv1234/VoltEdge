"""VoltEdge API: grid metrics and workload schedule optimization.

Run locally with:

    python -m uvicorn main:app --reload --port 8000
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator

from cluster_solver import (
    DEFAULT_POWER_LIMIT_PCT,
    MAX_JOBS,
    PRIORITIES,
    ClusterPlan,
    ClusterSpec,
    Job,
    baseline_modes,
    build_modes,
    evaluate_plan,
    example_jobs,
    optimize_cluster,
)
from database import DatabaseError, get_database
from grid_client import (
    DEFAULT_REGION,
    HORIZON_HOURS,
    REGIONS,
    GridForecast,
    UnknownRegionError,
    build_grid_client,
    classify_stress,
    next_local_hour,
)
from hardware import (
    CLUSTER_UNIT_PRESETS,
    DEFAULT_CLUSTER_UNITS,
    DEFAULT_HARDWARE,
    DEFAULT_IDLE_POWER_PCT,
    DEFAULT_RESTART_MINUTES,
    DEFAULT_RESTART_POWER_PCT,
    DEFAULT_UNITS,
    HARDWARE,
    HardwareError,
    build_cluster,
    custom_cluster,
)
from solver import InfeasibleScheduleError, ScheduleInputError, optimize_schedule

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("voltedge.api")

app = FastAPI(
    title="VoltEdge",
    description="Intelligent Workload Scheduler and Grid Arbitrage Engine",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

grid_client = build_grid_client()
# A cluster solve keeps one processor core busy for seconds, so limit how many run at once.
_cluster_solves = threading.BoundedSemaphore(2)


class RegionInfo(BaseModel):
    code: str
    name: str
    timezone: str


class GridHour(BaseModel):
    timestamp: datetime
    local_timestamp: datetime
    hour_of_day: int
    price_usd_mwh: float
    carbon_g_kwh: float
    stress_score: float
    stress_level: str
    is_stressed: bool
    price_estimated: bool
    carbon_estimated: bool


class GridSummary(BaseModel):
    mean_price_usd_mwh: float
    min_price_usd_mwh: float
    max_price_usd_mwh: float
    peak_price_local_timestamp: datetime
    mean_carbon_g_kwh: float
    min_carbon_g_kwh: float
    max_carbon_g_kwh: float
    peak_carbon_local_timestamp: datetime
    stressed_hours: int


class GridMetricsResponse(BaseModel):
    region: str
    region_name: str
    timezone: str
    source: str
    source_notice: str | None
    estimated_price_hours: int
    estimated_carbon_hours: int
    generated_at: datetime
    current: GridHour
    forecast: list[GridHour]
    summary: GridSummary
    persisted: bool
    storage_backend: str


class OptimizeRequest(BaseModel):
    required_hours: int = Field(..., ge=1, description="Exact compute hours the job needs.")
    hardware: str | None = Field(None, description=f"Hardware profile code. Defaults to {DEFAULT_HARDWARE}.")
    units: int | None = Field(None, ge=1, le=10_000, description=f"Nodes or racks. Defaults to {DEFAULT_UNITS}.")
    pue: float | None = Field(None, ge=1, le=3, description="Facility overhead. Defaults to the profile's value.")
    power_kw: float | None = Field(
        None, gt=0, le=10_000_000, description="Load at the meter in kW. Replaces hardware, units, and pue."
    )
    idle_power_pct: float = Field(
        DEFAULT_IDLE_POWER_PCT, ge=0, le=100, description="Load while paused, as a share of training power."
    )
    restart_minutes: float = Field(DEFAULT_RESTART_MINUTES, ge=0, le=60, description="Length of one start.")
    restart_power_pct: float = Field(
        DEFAULT_RESTART_POWER_PCT, ge=0, le=100, description="Load during a start, as a share of training power."
    )
    region: str = Field(DEFAULT_REGION, description="Grid region code.")
    submit_hour: int | None = Field(
        None, ge=0, le=23, description="Local hour at which the window starts. Simulated data only. Defaults to now."
    )
    deadline_hours: int = Field(
        HORIZON_HOURS, ge=1, le=HORIZON_HOURS, description="Hours from now by which the job must finish."
    )
    carbon_price_usd_per_tonne: float = Field(
        0.0, ge=0, le=10_000, description="Optional internal carbon price added to the objective."
    )
    persist: bool = Field(True, description="Store the schedule in the database.")

    @model_validator(mode="after")
    def _one_way_to_describe_power(self) -> OptimizeRequest:
        if self.power_kw is not None and any(v is not None for v in (self.hardware, self.units, self.pue)):
            raise ValueError("Send either power_kw or hardware, units, and pue, not both.")
        return self


class HardwareInfo(BaseModel):
    code: str
    name: str
    unit: str
    gpus_per_unit: int
    it_kw_per_unit: float
    default_pue: float
    power_caps_watts: list[int]


class ClusterInfo(BaseModel):
    hardware: str | None
    name: str
    units: int | None
    gpu_count: int | None
    it_kw: float | None
    pue: float | None
    meter_kw: float
    idle_kw: float
    restart_kw: float
    idle_power_pct: float
    restart_power_pct: float
    restart_minutes: float


class ScheduleHour(BaseModel):
    timestamp: datetime
    local_timestamp: datetime
    hour_of_day: int
    price_usd_mwh: float
    carbon_g_kwh: float
    stress_score: float
    is_stressed: bool
    price_estimated: bool
    carbon_estimated: bool
    run: int
    baseline_run: int


class ScheduleMetrics(BaseModel):
    energy_kwh: float
    baseline_energy_kwh: float
    optimized_cost_usd: float
    baseline_cost_usd: float
    cost_savings_usd: float
    cost_savings_pct: float
    optimized_carbon_kg: float
    baseline_carbon_kg: float
    carbon_avoided_kg: float
    optimized_stressed_hours: int
    baseline_stressed_hours: int
    stressed_hours_avoided: int
    optimized_starts: int
    baseline_starts: int
    optimized_idle_cost_usd: float
    baseline_idle_cost_usd: float
    optimized_restart_cost_usd: float
    baseline_restart_cost_usd: float


class OptimizeResponse(BaseModel):
    region: str
    region_name: str
    timezone: str
    source: str
    source_notice: str | None
    estimated_price_hours: int
    estimated_carbon_hours: int
    generated_at: datetime
    horizon_start: datetime
    required_hours: int
    deadline_hours: int
    power_kw: float
    cluster: ClusterInfo
    carbon_price_usd_per_tonne: float
    execution_mask: list[int]
    baseline_mask: list[int]
    hours: list[ScheduleHour]
    metrics: ScheduleMetrics
    solver_status: str
    persisted: bool
    storage_backend: str


def _load_forecast(region: str, submit_hour: int | None = None) -> GridForecast:
    if submit_hour is not None and grid_client.provider_name != "simulation":
        raise HTTPException(status_code=422, detail="A submission hour can only be chosen with simulated grid data.")
    try:
        start = None if submit_hour is None else next_local_hour(region, submit_hour)
        return grid_client.get_forecast(region=region, hours=HORIZON_HOURS, start=start)
    except UnknownRegionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Grid forecast failed for region '%s'.", region)
        raise HTTPException(status_code=502, detail=f"Grid data is unavailable: {exc}") from exc


def _persist_grid_logs(forecast: GridForecast) -> bool:
    rows = [
        {
            "region": forecast.region,
            "ts": point.timestamp.isoformat(),
            "price_usd_mwh": point.price_usd_mwh,
            "carbon_g_kwh": point.carbon_g_kwh,
            "stress_score": point.stress_score,
            "is_stressed": point.is_stressed,
            "price_estimated": point.price_estimated,
            "carbon_estimated": point.carbon_estimated,
            "source": forecast.source,
        }
        for point in forecast.points
    ]
    try:
        get_database().upsert_grid_logs(rows)
    except DatabaseError as exc:
        logger.warning("Grid logs were not stored: %s", exc)
        return False
    return True


def _grid_hour(point: Any) -> GridHour:
    return GridHour(
        timestamp=point.timestamp,
        local_timestamp=point.local_timestamp,
        hour_of_day=point.hour_of_day,
        price_usd_mwh=point.price_usd_mwh,
        carbon_g_kwh=point.carbon_g_kwh,
        stress_score=point.stress_score,
        stress_level=classify_stress(point.stress_score, point.is_stressed),
        is_stressed=point.is_stressed,
        price_estimated=point.price_estimated,
        carbon_estimated=point.carbon_estimated,
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


@app.get("/health")
def health() -> dict[str, Any]:
    database = get_database()
    return {
        "status": "ok",
        "storage_backend": database.backend_name,
        "storage_reachable": database.ping(),
        "grid_source": grid_client.provider_name,
    }


@app.get("/regions", response_model=list[RegionInfo])
def list_regions() -> list[RegionInfo]:
    return [
        RegionInfo(code=profile.code, name=profile.name, timezone=profile.timezone)
        for profile in REGIONS.values()
    ]


@app.get("/hardware", response_model=list[HardwareInfo])
def list_hardware() -> list[HardwareInfo]:
    """Return the hardware profiles that ``/schedule/optimize`` accepts."""
    return [
        HardwareInfo(**vars(profile), power_caps_watts=[cap.watts for cap in profile.power_caps])
        for profile in HARDWARE.values()
    ]


@app.get("/grid/metrics", response_model=GridMetricsResponse)
def grid_metrics(
    region: str = Query(DEFAULT_REGION, description="Grid region code."),
) -> GridMetricsResponse:
    """Return the current hour plus a 24-hour forecast of price, carbon, and grid stress."""
    forecast = _load_forecast(region)
    persisted = _persist_grid_logs(forecast)

    hours = [_grid_hour(point) for point in forecast.points]
    prices = forecast.prices
    carbon = forecast.carbon
    peak_price_index = max(range(len(prices)), key=lambda index: prices[index])
    peak_carbon_index = max(range(len(carbon)), key=lambda index: carbon[index])

    summary = GridSummary(
        mean_price_usd_mwh=round(sum(prices) / len(prices), 2),
        min_price_usd_mwh=min(prices),
        max_price_usd_mwh=max(prices),
        peak_price_local_timestamp=forecast.points[peak_price_index].local_timestamp,
        mean_carbon_g_kwh=round(sum(carbon) / len(carbon), 1),
        min_carbon_g_kwh=min(carbon),
        max_carbon_g_kwh=max(carbon),
        peak_carbon_local_timestamp=forecast.points[peak_carbon_index].local_timestamp,
        stressed_hours=sum(forecast.stressed),
    )
    return GridMetricsResponse(
        region=forecast.region,
        region_name=forecast.region_name,
        timezone=forecast.timezone,
        source=forecast.source,
        source_notice=forecast.notice,
        estimated_price_hours=sum(point.price_estimated for point in forecast.points),
        estimated_carbon_hours=sum(point.carbon_estimated for point in forecast.points),
        generated_at=forecast.generated_at,
        current=hours[0],
        forecast=hours,
        summary=summary,
        persisted=persisted,
        storage_backend=get_database().backend_name,
    )


@app.post("/schedule/optimize", response_model=OptimizeResponse)
def schedule_optimize(request: OptimizeRequest) -> OptimizeResponse:
    """Return the binary execution mask that minimizes the cost of the training job."""
    try:
        if request.power_kw is not None:
            cluster = custom_cluster(request.power_kw)
        else:
            cluster = build_cluster(
                request.hardware if request.hardware is not None else DEFAULT_HARDWARE,
                request.units if request.units is not None else DEFAULT_UNITS,
                request.pue,
            )
    except HardwareError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    idle_kw = cluster.meter_kw * request.idle_power_pct / 100.0
    restart_kw = cluster.meter_kw * request.restart_power_pct / 100.0
    forecast = _load_forecast(request.region, request.submit_hour)

    try:
        result = optimize_schedule(
            prices=forecast.prices,
            carbon=forecast.carbon,
            required_hours=request.required_hours,
            power_kw=cluster.meter_kw,
            deadline_hours=request.deadline_hours,
            carbon_price_usd_per_tonne=request.carbon_price_usd_per_tonne,
            idle_kw=idle_kw,
            restart_kw=restart_kw,
            restart_minutes=request.restart_minutes,
        )
    except (InfeasibleScheduleError, ScheduleInputError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Schedule optimization failed.")
        raise HTTPException(status_code=500, detail=f"Optimization failed: {exc}") from exc

    stressed = forecast.stressed
    optimized_stressed = sum(1 for flag, hot in zip(result.mask, stressed) if flag and hot)
    baseline_stressed = sum(1 for flag, hot in zip(result.baseline_mask, stressed) if flag and hot)

    metrics = ScheduleMetrics(
        energy_kwh=round(result.optimized.energy_kwh, 3),
        baseline_energy_kwh=round(result.baseline.energy_kwh, 3),
        optimized_cost_usd=round(result.optimized.cost_usd, 2),
        baseline_cost_usd=round(result.baseline.cost_usd, 2),
        cost_savings_usd=round(result.cost_savings_usd, 2),
        cost_savings_pct=round(result.cost_savings_pct, 2),
        optimized_carbon_kg=round(result.optimized.carbon_kg, 2),
        baseline_carbon_kg=round(result.baseline.carbon_kg, 2),
        carbon_avoided_kg=round(result.carbon_avoided_kg, 2),
        optimized_stressed_hours=optimized_stressed,
        baseline_stressed_hours=baseline_stressed,
        stressed_hours_avoided=baseline_stressed - optimized_stressed,
        optimized_starts=result.optimized.starts,
        baseline_starts=result.baseline.starts,
        optimized_idle_cost_usd=round(result.optimized.idle_cost_usd, 2),
        baseline_idle_cost_usd=round(result.baseline.idle_cost_usd, 2),
        optimized_restart_cost_usd=round(result.optimized.restart_cost_usd, 2),
        baseline_restart_cost_usd=round(result.baseline.restart_cost_usd, 2),
    )

    horizon_start = forecast.points[0].timestamp
    persisted = False
    if request.persist:
        _persist_grid_logs(forecast)
        try:
            get_database().insert_schedule(
                {
                    "region": forecast.region,
                    "horizon_start": horizon_start.isoformat(),
                    "required_hours": request.required_hours,
                    "deadline_hours": request.deadline_hours,
                    "power_kw": cluster.meter_kw,
                    "hardware": cluster.hardware,
                    "gpu_count": cluster.gpu_count,
                    "pue": cluster.pue,
                    "idle_power_pct": request.idle_power_pct,
                    "restart_power_pct": request.restart_power_pct,
                    "restart_minutes": request.restart_minutes,
                    "optimized_starts": result.optimized.starts,
                    "carbon_price_usd_per_tonne": request.carbon_price_usd_per_tonne,
                    "execution_mask": result.mask,
                    "baseline_mask": result.baseline_mask,
                    "optimized_cost_usd": metrics.optimized_cost_usd,
                    "baseline_cost_usd": metrics.baseline_cost_usd,
                    "cost_savings_pct": metrics.cost_savings_pct,
                    "carbon_avoided_kg": metrics.carbon_avoided_kg,
                    "stressed_hours_avoided": metrics.stressed_hours_avoided,
                    "solver_status": result.solver_status,
                    "data_source": forecast.source,
                }
            )
            persisted = True
        except DatabaseError as exc:
            logger.warning("Schedule was not stored: %s", exc)

    hours = [
        ScheduleHour(
            timestamp=point.timestamp,
            local_timestamp=point.local_timestamp,
            hour_of_day=point.hour_of_day,
            price_usd_mwh=point.price_usd_mwh,
            carbon_g_kwh=point.carbon_g_kwh,
            stress_score=point.stress_score,
            is_stressed=point.is_stressed,
            price_estimated=point.price_estimated,
            carbon_estimated=point.carbon_estimated,
            run=run,
            baseline_run=baseline_run,
        )
        for point, run, baseline_run in zip(forecast.points, result.mask, result.baseline_mask)
    ]

    return OptimizeResponse(
        region=forecast.region,
        region_name=forecast.region_name,
        timezone=forecast.timezone,
        source=forecast.source,
        source_notice=forecast.notice,
        estimated_price_hours=sum(point.price_estimated for point in forecast.points),
        estimated_carbon_hours=sum(point.carbon_estimated for point in forecast.points),
        generated_at=forecast.generated_at,
        horizon_start=horizon_start,
        required_hours=request.required_hours,
        deadline_hours=request.deadline_hours,
        power_kw=cluster.meter_kw,
        cluster=ClusterInfo(
            **vars(cluster),
            idle_kw=idle_kw,
            restart_kw=restart_kw,
            idle_power_pct=request.idle_power_pct,
            restart_power_pct=request.restart_power_pct,
            restart_minutes=request.restart_minutes,
        ),
        carbon_price_usd_per_tonne=request.carbon_price_usd_per_tonne,
        execution_mask=result.mask,
        baseline_mask=result.baseline_mask,
        hours=hours,
        metrics=metrics,
        solver_status=result.solver_status,
        persisted=persisted,
        storage_backend=get_database().backend_name,
    )


class JobSpec(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    nodes: int = Field(..., ge=1, le=10_000)
    hours: int = Field(..., ge=1, le=HORIZON_HOURS, description="Run time at full speed.")
    deadline_hours: int = Field(HORIZON_HOURS, ge=1, le=HORIZON_HOURS)
    priority: Literal["high", "medium", "low"] = "medium"
    flexible: bool = Field(True, description="If false, the job starts now and is never paused or capped.")


class ClusterRequest(BaseModel):
    region: str = Field(DEFAULT_REGION)
    submit_hour: int | None = Field(
        None, ge=0, le=23, description="Local hour at which the window starts. Simulated data only. Defaults to now."
    )
    hardware: str = Field(DEFAULT_HARDWARE, description="Hardware profile code.")
    units: int = Field(DEFAULT_CLUSTER_UNITS, ge=1, le=10_000, description="Nodes or racks in the whole cluster.")
    pue: float | None = Field(None, ge=1, le=3, description="Defaults to the profile's value.")
    power_limit_pct: float = Field(
        DEFAULT_POWER_LIMIT_PCT, gt=0, le=100, description="Shared limit, as a share of the cluster at full speed."
    )
    power_capping: bool = Field(True, description="Allow GPU power caps, where measurements exist.")
    jobs: list[JobSpec] | None = Field(None, min_length=1, max_length=MAX_JOBS, description="Defaults to the example mix.")
    idle_power_pct: float = Field(DEFAULT_IDLE_POWER_PCT, ge=0, le=100)
    restart_minutes: float = Field(DEFAULT_RESTART_MINUTES, ge=0, le=60)
    restart_power_pct: float = Field(DEFAULT_RESTART_POWER_PCT, ge=0, le=100)
    carbon_price_usd_per_tonne: float = Field(0.0, ge=0, le=10_000)


class JobResult(JobSpec):
    modes: list[str | None]
    pauses: int
    finish_hour: int | None
    unfinished_hours: float


class PlanResult(BaseModel):
    jobs: list[JobResult]
    load_kw: list[float]
    peak_kw: float
    energy_kwh: float
    cost_usd: float
    carbon_kg: float
    unfinished_node_hours: dict[str, float]


class ClusterResponse(BaseModel):
    region: str
    region_name: str
    timezone: str
    source: str
    source_notice: str | None
    estimated_price_hours: int
    estimated_carbon_hours: int
    cluster: ClusterInfo
    power_limit_kw: float
    power_capping: bool
    hours: list[GridHour]
    optimized: PlanResult
    baseline: PlanResult
    same_work_completed: bool = Field(..., description="Costs are only comparable when this is true.")
    cost_savings_usd: float
    cost_savings_pct: float
    carbon_avoided_kg: float
    solver_status: str
    optimality_gap_usd: float | None


def _plan_result(plan: ClusterPlan) -> PlanResult:
    return PlanResult(
        jobs=[
            JobResult(
                **vars(item.job),
                modes=item.modes,
                pauses=max(item.starts - 1, 0),
                finish_hour=item.finish_hour,
                unfinished_hours=round(item.unfinished_hours, 3),
            )
            for item in plan.jobs
        ],
        load_kw=[round(value, 2) for value in plan.load_kw],
        peak_kw=round(plan.peak_kw, 2),
        energy_kwh=round(plan.energy_kwh, 2),
        cost_usd=round(plan.cost_usd, 2),
        carbon_kg=round(plan.carbon_kg, 2),
        unfinished_node_hours={level: round(value, 2) for level, value in plan.unfinished_node_hours.items()},
    )


@app.get("/cluster/example")
def cluster_example(units: int = Query(DEFAULT_CLUSTER_UNITS, ge=1, le=10_000)) -> dict[str, Any]:
    """Return the cluster size presets and the example job mix for a cluster size."""
    try:
        jobs = example_jobs(units)
    except ScheduleInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"unit_presets": CLUSTER_UNIT_PRESETS, "units": units, "jobs": [JobSpec(**vars(job)) for job in jobs]}


@app.post("/cluster/optimize", response_model=ClusterResponse)
def cluster_optimize(request: ClusterRequest) -> ClusterResponse:
    """Schedule several jobs on one cluster under a shared power limit."""
    try:
        cluster = build_cluster(request.hardware, request.units, request.pue)
        capping = request.power_capping and bool(HARDWARE[cluster.hardware].power_caps)
        spec = ClusterSpec(
            nodes=cluster.units,
            node_kw=cluster.meter_kw / cluster.units,
            power_limit_kw=cluster.meter_kw * request.power_limit_pct / 100.0,
            idle_share=request.idle_power_pct / 100.0,
            restart_share=request.restart_power_pct / 100.0,
            restart_minutes=request.restart_minutes,
            modes=build_modes(cluster.hardware, capping),
        )
        if request.jobs is None:
            jobs = example_jobs(cluster.units)
        else:
            jobs = [Job(**job.model_dump()) for job in request.jobs]
    except (HardwareError, ScheduleInputError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    forecast = _load_forecast(request.region, request.submit_hour)
    prices, carbon = forecast.prices, forecast.carbon

    try:
        with _cluster_solves:
            optimized = optimize_cluster(jobs, spec, prices, carbon, request.carbon_price_usd_per_tonne)
        baseline = evaluate_plan(jobs, baseline_modes(jobs, spec, len(prices)), spec, prices, carbon)
    except ScheduleInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Cluster optimization failed.")
        raise HTTPException(status_code=500, detail=f"Optimization failed: {exc}") from exc

    missed, queue_missed = optimized.unfinished_node_hours, baseline.unfinished_node_hours
    saved = baseline.cost_usd - optimized.cost_usd
    return ClusterResponse(
        region=forecast.region,
        region_name=forecast.region_name,
        timezone=forecast.timezone,
        source=forecast.source,
        source_notice=forecast.notice,
        estimated_price_hours=sum(point.price_estimated for point in forecast.points),
        estimated_carbon_hours=sum(point.carbon_estimated for point in forecast.points),
        cluster=ClusterInfo(
            **vars(cluster),
            idle_kw=cluster.meter_kw * spec.idle_share,
            restart_kw=cluster.meter_kw * spec.restart_share,
            idle_power_pct=request.idle_power_pct,
            restart_power_pct=request.restart_power_pct,
            restart_minutes=request.restart_minutes,
        ),
        power_limit_kw=spec.power_limit_kw,
        power_capping=capping,
        hours=[_grid_hour(point) for point in forecast.points],
        optimized=_plan_result(optimized),
        baseline=_plan_result(baseline),
        same_work_completed=all(abs(missed[level] - queue_missed[level]) < 0.01 for level in PRIORITIES),
        cost_savings_usd=round(saved, 2),
        cost_savings_pct=round(100.0 * saved / abs(baseline.cost_usd), 2) if abs(baseline.cost_usd) > 1e-9 else 0.0,
        carbon_avoided_kg=round(baseline.carbon_kg - optimized.carbon_kg, 2),
        solver_status=optimized.solver_status,
        optimality_gap_usd=None if optimized.optimality_gap_usd is None else round(optimized.optimality_gap_usd, 2),
    )


@app.get("/schedule/history")
def schedule_history(limit: int = Query(20, ge=1, le=200)) -> dict[str, Any]:
    """Return the most recently stored schedules."""
    database = get_database()
    try:
        schedules = database.fetch_recent_schedules(limit=limit)
    except DatabaseError as exc:
        raise HTTPException(status_code=503, detail=f"Schedule history is unavailable: {exc}") from exc
    return {"storage_backend": database.backend_name, "count": len(schedules), "schedules": schedules}
