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
| VoltEdge | Picks the cheapest hours, weighing the cost of every pause | Published prices |
| Perfect foresight | Picks the cheapest hours | All actual prices |

"One block" shows what remains if a job cannot pause. "Perfect foresight" is a
ceiling that no real scheduler can beat.

## No look-ahead

CAISO publishes tomorrow's day-ahead prices in the early afternoon. The backtest
treats them as known from 13:00 Pacific. A job submitted at 09:00 therefore does
not know the prices after midnight. As in the live app, each unknown hour reuses
the price of the same hour one day earlier. The schedule is then billed at the
actual price.

## What the bill includes

Every policy is billed for the full 24-hour window:

1. Training power while the job runs.
2. Idle power, 23% of training power, in every other hour. This assumes the servers stay
   on and do no other work.
3. Each start, including the first: 17 minutes at 33% of training power, replacing idle
   power at the end of the previous hour.

Load is measured at the meter, so it includes cooling. The results also show other
assumptions, from job energy alone to a worst case. See
[hardware and power scaling](hardware.md) and [restart cost evidence](restart-costs.md).

## How savings are calculated

Savings are the reduction in the total bill over all jobs, not the average of each job's
percentage. Solar pushes some midday prices to zero or below, and a percentage of a
near-zero cost is meaningless. Costs are per MW of load at the meter, because cost scales
linearly with power. The results convert them to real clusters.

The replay uses a dynamic program for speed. Tests check it against brute force and
against the app's mixed-integer solver.

## What the results show

1. **Idle power is the largest correction.** It cuts dollar savings for a 6-hour job from
   $132.10 to $101.72 per MW, exactly 23%. The percentage falls further, from
   69.2% to 31.5%, because the bill now also contains idle hours that no schedule can
   avoid.
2. **Submission time matters.** A 6-hour job submitted at 09:00 saves 0.8%, because it is
   already at the start of the cheap solar period. At 18:00 it saves 44.4%.
3. **Timing beats pausing.** One unbroken block captures 30.3 of the 31.5 points. The
   benefit of pausing grows with longer jobs.
4. **Restart energy costs little, but it reduces pausing.** Average pauses fall from 0.50 to
   0.27 per job in the worst case.
5. **Total savings rise slightly with restart cost.** This is not a benefit of restarts. Both
   schedules pay for their first start, and VoltEdge's usually falls in a cheaper hour.
6. **Unknown prices cost little.** VoltEdge lands within half a point of perfect foresight,
   because the daily price shape repeats.
7. **Savings are shrinking.** They fell in each of the three years.

Some monthly percentages in `summary.json` exceed 100%. In those months the average cost was
negative, meaning the wholesale price paid the cluster to run. The chart uses dollars for
that reason.

## Limits

1. Prices are wholesale. A data center on a retail tariff also pays delivery and demand
   charges, so its percentage savings on the full bill would be smaller.
2. Hardware ratings are maximums, so dollar amounts are on the high side.
3. The value of idle GPUs is not counted. Delaying a job on expensive hardware can cost more
   than the electricity saved.
4. If paused servers do other work or are switched off, the job-energy-only row is closer to
   the truth.
5. Overlapping hourly submissions are not independent samples, so the number of jobs
   overstates the statistical evidence.
6. The schedule is fixed at submission. It is not revised when new prices arrive.
7. One location, one job at a time, and no carbon results.
