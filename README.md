# VoltEdge

[![Tests](https://github.com/djv1234/VoltEdge/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/djv1234/VoltEdge/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

VoltEdge decides when to run a power-hungry AI training job. It reads a 24-hour
forecast of electricity prices (LMP) and carbon intensity for a grid region,
then uses mixed-integer programming to pick the cheapest hours that still meet
the deadline.

![VoltEdge dashboard with the optimized schedule over price and carbon curves](docs/dashboard.png)

*The dashboard running on the built-in simulation, for a job submitted at 13:00 in
California. Savings depend heavily on the submission time. See the results below for
real prices.*

## Results on real prices

Three years of CAISO day-ahead prices (December 2023 through November 2026), one
6-hour job submitted at every hour, using only prices already published at that time:

| Jobs submitted | Wholesale energy cost saved vs. starting immediately |
|---|---|
| At any hour, day or night | 69.2% |
| Weekdays, 09:00 to 16:59 | 57.5% |
| At 09:00 | 4.3% |

![Monthly cost of a 6-hour job, started immediately or scheduled by VoltEdge](docs/backtest/monthly_cost.png)

What the numbers mean:

* Most of the gain comes from moving work into cheap midday solar hours. One unbroken,
  well-timed block already saves 66.4%. Pausing adds about 3 points.
* On average, that extra gain disappears once a pause costs more than $10.58 per MW.
* Savings fell every year: 80.5%, then 69.3%, then 56.3%.
* The average saving is $132 per job for each MW of load. These are wholesale energy
  prices. Retail tariffs, demand charges, and idle GPUs are not included.

See the [full results](docs/backtest/results.md), the [method and its
limits](docs/backtest.md), and the [decision log](docs/decisions.md).

## How it works

```mermaid
flowchart LR
    SIM[Built-in simulation] --> GRID[Grid client]
    LIVE[CAISO prices and EIA fuel mix] --> GRID
    GRID --> API[FastAPI backend]
    API <--> SOLVER[PuLP and CBC solver]
    API <--> DB[(SQLite or Supabase)]
    UI[Streamlit dashboard] <--> API
```

## Modules

| File | Purpose |
|------|---------|
| `database.py` | Supabase client with automatic fallback to local SQLite |
| `grid_client.py` | Grid data client and the built-in diurnal simulation engine |
| `live_provider.py` | Live CAISO prices and EIA-based carbon intensity |
| `solver.py` | PuLP (CBC) binary program, with an exact greedy fallback |
| `backtest.py` | Backtest on historical CAISO day-ahead prices |
| `main.py` | FastAPI backend |
| `app.py` | Streamlit dashboard |
| `supabase_schema.sql` | Tables for Supabase |
| `tests/` | Test suite |

## Quick start

VoltEdge needs Python 3.11, 3.12, or 3.13. No accounts or API keys are required.
The commands call the virtual environment's Python directly, so there is no
activation step to forget in the second terminal.

```bash
git clone https://github.com/djv1234/VoltEdge.git
```

```bash
cd VoltEdge
```

### Windows

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

Start the API:

```powershell
.venv\Scripts\python -m uvicorn main:app --port 8000
```

Start the dashboard in a second terminal, from the same folder:

```powershell
.venv\Scripts\python -m streamlit run app.py
```

### macOS and Linux

```bash
python3 -m venv .venv
```

```bash
.venv/bin/python -m pip install -r requirements.txt
```

Start the API:

```bash
.venv/bin/python -m uvicorn main:app --port 8000
```

Start the dashboard in a second terminal, from the same folder:

```bash
.venv/bin/python -m streamlit run app.py
```

### Open the dashboard

Open http://localhost:8501. With no configuration, the app uses simulated grid
data and stores records in `voltedge_local.db` (SQLite).

If you see `ModuleNotFoundError`, the command ran with a different Python than
the one in `.venv`. Use the full commands above.

To change settings, copy `.env.example` to `.env`, edit it, and restart both
processes.

## API

| Endpoint | Description |
|----------|-------------|
| `GET /grid/metrics?region=CAISO` | Current hour plus 24-hour forecast of price, carbon, and stress |
| `POST /schedule/optimize` | Returns the binary execution mask and savings metrics |
| `GET /schedule/history` | Recently stored schedules |
| `GET /regions` | Supported region codes |
| `GET /health` | Storage backend and grid data source in use |

Example request:

```bash
curl -X POST http://localhost:8000/schedule/optimize -H "content-type: application/json" -d '{"required_hours": 6, "power_kw": 500}'
```

Interactive API docs: http://localhost:8000/docs

## Optimization model

For each hour `t` in the 24-hour horizon, the binary variable `x_t` states
whether the GPUs run.

* Objective: minimize `sum(x_t * power_MW * price_t)`. An optional internal
  carbon price adds `carbon_price * power_kW * carbon_t / 1e6` per hour.
* Constraint: `sum(x_t) == required_hours`.
* Constraint: `x_t == 0` for every hour at or after the deadline.

A stressed grid hour is one of the 5 hours in the 24-hour window with the
highest stress score, where the score blends normalized price (60%) and
normalized carbon intensity (40%). `VOLTEDGE_STRESSED_HOURS` accepts 4, 5, or 6.

The savings metrics compare the optimized schedule against a baseline that
starts the job immediately and runs it without pausing.

## Supabase

1. Create a Supabase project.
2. Run `supabase_schema.sql` in the SQL Editor.
3. Copy `.env.example` to `.env`, then set `SUPABASE_URL` and `SUPABASE_KEY`
   (the secret, server-side key).
4. Restart the API. `GET /health` reports `"storage_backend": "supabase"`.

If Supabase is unreachable or the tables are missing, the API logs a warning
and uses SQLite.

## Grid data

VoltEdge has two data sources and picks one at startup.

**Simulation (default).** Synthetic diurnal curves for CAISO, ERCOT, PJM, and
NYISO. The CAISO curves are fitted to three years of average hourly prices and fuel
mix. They describe an average day, without seasons, price spikes, or negative prices.
The other regions are illustrative and not based on measured data.

**Live data for CAISO.** Enabled when `EIA_API_KEY` is set in `.env`.

| Signal | Source | Key |
|--------|--------|-----|
| Price | CAISO day-ahead hourly LMP at one trading hub, read through the open-source `gridstatus` library | None |
| Carbon intensity | EIA Open Data API v2, hourly generation by fuel type for the CISO balancing authority | Free key from https://www.eia.gov/opendata/register.php |

Limits of the live data:

* CAISO publishes the next day's prices in the afternoon. Until then, hours
  past local midnight reuse the price of the same hour from the latest
  published day and carry `price_estimated: true`.
* EIA publishes the fuel mix several hours after the fact and offers no
  forecast. Carbon intensity for each hour reuses the fuel mix of the same hour
  of day from the latest published day and carries `carbon_estimated: true`.
* Carbon intensity covers generation inside the balancing authority and ignores
  imports. The emission factors in `live_provider.py` are approximations.
* Other regions keep using the simulation, and the API says so in
  `source_notice`.
* If either feed fails, the API falls back to the simulation and reports the
  reason in `source_notice`. Responses are cached for 15 minutes.

Set `VOLTEDGE_GRID_SOURCE=simulation` to force the simulation. Set
`VOLTEDGE_CAISO_NODE` to price a different node (default `TH_SP15_GEN-APND`).

To add another live feed, implement the `GridDataProvider` protocol in
`grid_client.py`.

## Current limits

* The model schedules one job at a time over at most 24 hours.
* Pausing and resuming is free. Real training jobs pay for checkpoints and
  restarts, so the reported savings are an upper bound for jobs that pause.
* With one job and no pause cost, choosing the cheapest hours by sorting gives
  the same optimum as the solver. The mixed-integer model is the base for the
  constraints in the roadmap.
* A paused cluster is treated as drawing no power. Real servers draw power while idle.

## Roadmap

1. Pause and restart costs, and minimum run lengths. See the
   [evidence on restart costs](docs/restart-costs.md).
2. Several concurrent jobs with deadlines and priorities under a shared power limit.
3. A repeat of the backtest with those constraints, and a public demo.

## Tests

Windows:

```powershell
.venv\Scripts\python -m pytest -q
```

macOS and Linux:

```bash
.venv/bin/python -m pytest -q
```

GitHub Actions runs the suite on Linux and Windows for every push.

## License

[MIT](LICENSE)
