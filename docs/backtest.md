# Backtest method

The backtest asks one question: had VoltEdge scheduled a job at every hour of the
last three years, how much would the electricity have cost compared with starting
each job immediately?

The numbers are in [backtest/results.md](backtest/results.md).

## Reproduce it

From the project folder on Windows:

```powershell
.venv\Scripts\python backtest.py download
```

```powershell
.venv\Scripts\python backtest.py run
```

On macOS or Linux, use `.venv/bin/python` instead. The download needs no account.
It fetches 36 months one at a time, pauses between requests, and can be stopped
and restarted. CAISO removes old data over time, so the earliest months will
eventually stop being available.

## Data

Hourly day-ahead LMP from CAISO OASIS at the SP15 trading hub
(`TH_SP15_GEN-APND`), from 2023-12-01 up to 2026-12-01 Pacific time. Each month
must contain exactly one finite price for every hour, or the run stops. Nothing is
interpolated.

## What is compared

One job is submitted at every hour that has a full 24-hour window ahead of it. The
job must finish inside that window.

| Policy | Rule | Information used |
|---|---|---|
| Start now | Runs immediately without pausing | None |
| One block | Waits for the cheapest unbroken block | Published prices |
| VoltEdge | Picks the cheapest hours, pausing freely | Published prices |
| Perfect foresight | Picks the cheapest hours | All actual prices |

"One block" shows what remains if a job cannot pause. "Perfect foresight" is a
ceiling that no real scheduler can beat.

## No look-ahead

CAISO publishes tomorrow's day-ahead prices in the early afternoon. The backtest
treats them as known from 13:00 Pacific. A job submitted at 09:00 therefore does
not know the prices after midnight. As in the live app, each unknown hour reuses
the price of the same hour one day earlier. The schedule is then billed at the
actual price.

## How savings are calculated

Savings are the reduction in the total bill over all jobs, not the average of each
job's percentage. Solar pushes some midday prices to zero or below, and a
percentage of a near-zero cost is meaningless. Costs are per MW of load, because
cost scales linearly with power.

The replay uses the greedy solver for speed. A test checks that it reaches the same
cost as the mixed-integer solver.

## What the results show

1. **Submission time matters most.** Jobs submitted late in the day save the most,
   because they can wait for the next midday solar hours. A 6-hour job submitted at
   09:00 saves 4.3%, because it is already at the start of the cheap period.
2. **Timing beats pausing.** For a 6-hour job, one unbroken block captures 66.4 of the
   69.2 points. The benefit of pausing grows with longer jobs.
3. **Unknown prices cost little.** VoltEdge lands within about 1 point of perfect
   foresight, because the daily price shape repeats.
4. **Restart costs could erase the benefit of pausing.** For a 6-hour job, free pausing
   stops paying at $10.58 per MW per pause. As a rough comparison, 31 minutes at full
   power and the mean price of $31.86 per MWh costs about $16.50 per MW. Restarts in
   cheap hours would cost less.
5. **Savings are shrinking.** They fell in each of the three years.

Some monthly percentages in `summary.json` exceed 100%. In those months VoltEdge's
average cost was negative, meaning the wholesale price paid the job to run. The chart
uses dollars for that reason.

## Limits

1. Prices are wholesale. A data center on a retail tariff also pays delivery and
   demand charges, so its percentage savings on the full bill would be smaller.
2. Pausing is free in the VoltEdge policy. The results report the break-even cost
   per pause instead of assuming a restart cost.
3. Paused hardware draws no power here. An idle 8-GPU H100 server
   [measured at 1.86 kW](https://arxiv.org/abs/2412.08602) used 23% of its 7.92 kW
   training power. If paused servers stay on and do no other work, dollar savings
   would shrink by about that share.
4. Idle hardware costs nothing here. Delaying a job on expensive GPUs has a real
   cost that can exceed the electricity saved.
5. Overlapping hourly submissions are not independent samples, so the number of jobs
   overstates the statistical evidence.
6. The schedule is fixed at submission. It is not revised when new prices arrive.
7. One location, one job at a time, and no carbon results.
