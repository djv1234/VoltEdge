# Decision log

This log separates two things: decisions made by the project owner, Dmitry Volf, and
implementation choices made while building them. "Reason given" records what the owner
said. "Technical rationale" is technical context added during implementation.

## Owner decisions

### 1. Release under the MIT license

* Decision: MIT, copyright Dmitry Volf.
* Reason given: VoltEdge is meant to be an open source project.
* Technical rationale: MIT is short and permissive. Without a license, others have no
  clear right to reuse the code.

### 2. Use SQLite backend for the public demo

* Decision: keep hosted database capacity free for other work.
* Reason given: to simplify hosting and focus on engineering the solution instead.
* Technical rationale: SQLite eliminates cold-start dependencies, lowers latency, and eliminates external infrastructure dependencies.

### 3. Prove savings on real prices

* Decision: backtest on years of market data (CAISO).
* Reason given: the project needs evidence across real prices, not just simulations.
* Technical rationale: the simulated curves are illustrative, so they cannot support a
  savings claim.

### 4. Start with three years of California data

* Decision: CAISO only, about three years.
* Reason given: three years gives enough to start without overloading the software with data.
* Technical rationale: three full years cover every season three times. CAISO keeps
  [most reports for 39 months](https://www.caiso.com/Documents/OASIS-Frequently-Asked-Questions.pdf),
  so a much longer window is not available from the same source.

### 5. Build toward commercial constraints

* Decision: add pause and restart costs, concurrent jobs, and shared power limits.
* Reason given: a real commercial application would handle them.
* Technical rationale: with one job and free pausing, sorting the hours by price is
  already optimal. These constraints are what make an optimizer necessary.

### 6. Give jobs deadlines and priorities

* Decision: include both from the first version of multi-job scheduling.
* Reason given: expanding the application to face real-world constraints.
* Technical rationale: when power is limited, deadlines alone cannot say which job
  should give way.

### 7. Build the backtest first

* Decision: backtest, then restart costs, then concurrent jobs, then a new backtest and
  a public demo.
* Reason given: get meaningful baseline costs prior to full build.
* Technical rationale: the backtest gives every later feature a baseline to be measured
  against.

### 8. Fix the California simulation before adding features

* Decision: correct the simulated price shape first.
* Reason given: the owner approved this recommendation.
* Technical rationale: the simulation is the first thing a visitor sees, and it placed
  the cheapest hours overnight. The backtest showed they are around midday.

### 9. Model real GPU platforms at the meter

* Decision: offer H100/H200, B200, GB200 NVL72, and GB300 NVL72 profiles, and multiply IT
  power by PUE.
* Reason given: to make the project more realistic.
* Technical rationale: a scheduler buys power at the meter, which includes cooling. See
  [hardware and power scaling](hardware.md).

### 10. Charge for idle power and make it a setting

* Decision: paused servers draw 23% of training power by default.
* Reason given: a study measured this idle draw, so the costs must include it.
* Technical rationale: ignoring it more than doubled the reported percentage savings.

### 11. Scale restart power from the NLR study

* Decision: apply the NLR measurements to the project's cluster size. This replaced an
  earlier plan to default to full power, which remains available as a worst case.
* Reason given: results should scale with the number of GPUs.
* Technical rationale: the study found that power scales linearly with nodes. Restart time
  does not, so it is a separate setting.

## Implementation choices, open to review

| Choice | Why | Alternative |
|---|---|---|
| Window from 2023-12-01 up to 2026-12-01 | The 36 most recent complete months when built | Any whole months, through `--start` and `--end` |
| SP15 trading hub | Already the live app's default | Another node, through `--node` |
| Day-ahead prices | Published before the day starts, so a scheduler can plan on them | Real-time prices, which are not known in advance |
| Hide prices that were unpublished at submission | Using them would inflate the savings | None that is honest |
| Prices known from 13:00 Pacific | [CAISO's stated publication time](https://www.caiso.com/market-operations/products-services) | The results include a 16:00 stress test, because CAISO met the target on [22 of 31 days in October 2026](https://www.caiso.com/documents/extended-day-ahead-market-performance-october-report.pdf) |
| One submission at every hour | Avoids picking favorable start times | Weighting by real submission times, if data becomes available |
| Savings on the total bill | Per-job percentages break down when prices are near zero | None |
| Report workday submissions separately | Equal weighting includes night submissions, which save more than daytime ones | One headline number, which would mislead |
| Bill the whole 24-hour window | Idle power is drawn before and after the job too | Billing only until the job ends |
| Restart energy never earns money at negative prices | Otherwise the solver restarts jobs just to burn paid-for energy | Billing it at the negative price |
| Restart in the paused hour before resuming | Takes no productive time, because restarts are shorter than an hour | Adding lost time to the job |
| "One block" comparison | Shows what remains if a job cannot pause | None |
| Job lengths of 4, 6, 8, and 12 hours | Covers short jobs up to half of the window | `--job-hours` |
| Fit the CAISO simulation to averages by hour | Gives a realistic daily shape without republishing market data. A test checks the fit | Replaying real days, which would need the price files |
| CAISO carbon from 74 sampled days | One day in every 15 covers all seasons with few requests to [CAISO's site](https://www.caiso.com/outlook/history/20231201/fuelsource.csv) | Every day in the window |
| Do not commit the price files | [CAISO's terms](https://www.caiso.com/privacy-terms-of-use) claim ownership of its data and limit republication | `python backtest.py download` recreates them |
