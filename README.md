# VoltEdge

[![Live demo](https://img.shields.io/badge/live_demo-Streamlit-0f7a54.svg)](https://voltedge.streamlit.app)
[![Tests](https://github.com/djv1234/VoltEdge/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/djv1234/VoltEdge/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Train AI models when electricity is cheap.** [Try the live demo](https://voltedge.streamlit.app).
No account needed. The schedulers use simulated prices, and the results page shows real ones.
If the app is asleep, wake it with one click.

Electricity prices change every hour. VoltEdge finds the cheapest hours for AI training jobs
that can wait, while meeting their deadlines and staying under a power limit.

* **One job:** choose hours by price and carbon, and weigh the cost of every pause.
* **Shared cluster:** schedule many jobs on up to 4,096 GPUs and beyond, with deadlines, strict
  priorities, one power limit, and GPU power caps.
* **Real hardware:** H100, H200, B200, GB200, and GB300 profiles with cooling, idle power, and
  restarts.
* **Real prices:** backtested on three years of California market data, without look-ahead.

![VoltEdge overview page with headline savings and monthly cost](docs/overview.png)

## Results on real prices

Three years of CAISO day-ahead prices (December 2023 through November 2026), one
6-hour job submitted at every hour, using only prices already published at that time:

| Jobs submitted | Saved on the 24-hour electricity bill |
|---|---|
| At any hour, day or night | 31.5% |
| Weekdays, 09:00 to 16:59 | 23.1% |
| At 09:00 | 0.8% |

For 256 H100 GPUs drawing 440.6 kW at the meter, that is an average of
$44.92 per job. The bill includes cooling, idle power before, during, and
after the job, and restarts.

![Monthly cost of a 6-hour job, started immediately or scheduled by VoltEdge](docs/backtest/monthly_cost.png)

What the numbers mean:

* **Idle power matters.** Counting only the running job, savings would look like
  69.2%. Servers that stay on while paused cut the dollars saved by 23%, and
  they also enlarge the bill that the percentage is measured against.
* **Timing beats pausing.** One unbroken, well-timed block saves 30.3%.
* **Restart costs are small in dollars, but they change the schedule.** Average pauses per
  job drop from 0.50 with free restarts to 0.27 in the worst case.
* **Savings fell every year:** 36.7%, then 31.6%, then 25.6%.
* These are wholesale energy prices. Retail tariffs, demand charges, and the value of idle
  GPUs are not included.

See the [full results](docs/backtest/results.md), the [method and its
limits](docs/backtest.md), and the [decision log](docs/decisions.md).

![One job: the optimized schedule over price and carbon curves](docs/dashboard.png)

*Simulated prices, for a job submitted at 13:00 in California.*

### Many jobs, one power limit

The shared cluster view schedules eight jobs on 4,096 H100 GPUs. The cluster draws 7.05 MW at
full speed but may use only 75% of that. Jobs have deadlines and strict priorities.

![Shared cluster view with price, load against the power limit, and one row per job](docs/cluster.png)

*Simulated prices.*

On 333 batches of real CAISO prices, compared with a queue under the same limit:

| Policy | Saved at the 75% limit | Saved with no limit |
|---|---|---|
| Pausing only | 12.4% | 21.0% |
| Pausing and GPU power caps | 20.4% | 23.6% |

Power capping recovers almost all of the savings that the power limit takes away. Cap speeds
are [published H100 measurements](docs/hardware.md#power-capping). The job mix comes from a
field trial, but its hours and deadlines are examples. See the
[method and limits](docs/cluster.md) and the [full results](docs/backtest/cluster.md).

## How it works

```mermaid
flowchart LR
    SIM[Built-in simulation] --> GRID[Grid client]
    LIVE[CAISO prices and EIA fuel mix] --> GRID
    GRID --> API[FastAPI backend]
    API <--> SOLVER[Single-job solver, CBC]
    API <--> CLUSTER[Shared cluster solver, HiGHS]
    API <--> DB[(SQLite or Supabase)]
    UI[Streamlit dashboard] <--> API
```

## Modules

| File | Purpose |
|------|---------|
| `database.py` | Supabase client with automatic fallback to local SQLite |
| `grid_client.py` | Grid data client and the built-in diurnal simulation engine |
| `live_provider.py` | Live CAISO prices and EIA-based carbon intensity |
| `solver.py` | PuLP (CBC) binary program, with an exact dynamic program as fallback |
| `cluster_solver.py` | Many jobs under a shared power limit, with priorities and power caps |
| `hardware.py` | GPU profiles, power caps, PUE, and cluster sizing |
| `backtest.py` | Backtest on historical CAISO day-ahead prices |
| `cluster_backtest.py` | Backtest of the shared cluster |
| `main.py` | FastAPI backend |
| `app.py` | Streamlit entry point |
| `dashboard/` | Dashboard pages, charts, and the client that can start the API |
| `supabase_schema.sql` | Tables for Supabase |
| `tests/` | Test suite |

## Quick start

VoltEdge needs Python 3.11, 3.12, or 3.13. No accounts or API keys are required.
The commands call the virtual environment's Python directly, so there is no
activation step to forget.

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

Start VoltEdge:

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

Start VoltEdge:

```bash
.venv/bin/python -m streamlit run app.py
```

### Open the dashboard

Open http://localhost:8501. With no configuration, the app uses simulated grid
data and stores records in `voltedge_local.db` (SQLite).

If you see `ModuleNotFoundError`, the command ran with a different Python than
the one in `.venv`. Use the full commands above.

To change settings, copy `.env.example` to `.env`, edit it, and restart VoltEdge. To put
the dashboard online, see [Host the demo](docs/deploy.md).

## API

The dashboard starts its own private API. To use the API directly, run it on its own:

```bash
python -m uvicorn main:app --port 8000
```

Use the same Python as above, for example `.venv\Scripts\python` on Windows. Set
`VOLTEDGE_API_URL=http://localhost:8000` in `.env` to connect the dashboard to it.

| Endpoint | Description |
|----------|-------------|
| `GET /grid/metrics?region=CAISO` | Current hour plus 24-hour forecast of price, carbon, and stress |
| `POST /schedule/optimize` | Returns the binary execution mask and savings metrics |
| `POST /cluster/optimize` | Schedules many jobs under a shared power limit |
| `GET /cluster/example` | The example job mix for any cluster size |
| `GET /schedule/history` | Recently stored schedules |
| `GET /hardware` | GPU profiles and their rated power |
| `GET /regions` | Supported region codes |
| `GET /health` | Storage backend and grid data source in use |

Example request:

```bash
curl -X POST http://localhost:8000/schedule/optimize -H "content-type: application/json" -d '{"required_hours": 6, "hardware": "H100", "units": 32}'
```

`submit_hour` starts the window at a chosen local hour when the grid data is simulated.
Send `power_kw` instead of `hardware` and `units` to enter a load directly.
`idle_power_pct`, `restart_minutes`, and `restart_power_pct` override the defaults.

Interactive API docs: http://localhost:8000/docs

## Optimization model

For each hour `t`, the binary variable `run[t]` states whether the job runs and
`start[t]` states whether it starts or resumes. `u[t]` is the cost of one kWh: the price
plus an optional carbon price times the carbon intensity.

```
minimize    sum( u[t] * P_idle )
          + sum( run[t] * u[t] * (P_active - P_idle) )
          + sum( start[t] * u[t-1] * (P_restart - P_idle) * restart_minutes / 60 )

subject to  sum( run[t] ) == required_hours
            run[t] == 0                       at or after the deadline
            start[t] >= run[t] - run[t-1]
            start[t] <= run[t]
            start[t] <= 1 - run[t-1]
```

A restart happens at the end of the paused hour before the job resumes. Restart energy
never earns money when prices are negative, so the solver has no reason to waste power.
CBC solves the model, and an exact dynamic program takes over if CBC fails.

The default job uses 32 H100 nodes. The shared cluster extends this model to many jobs and to
several speeds per job, as described in [its method](docs/cluster.md). See [hardware and power scaling](docs/hardware.md)
and the [evidence for restart costs](docs/restart-costs.md).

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

* Schedules cover at most 24 hours, and all jobs are known at the start.
* Power capping is available in the shared cluster view, for H100 and H200 only.
* Carbon can be priced, but there is no hard emissions limit. Carbon intensity is the grid
  average, not the marginal rate.
* Hardware ratings are maximums, so dollar amounts are on the high side.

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
