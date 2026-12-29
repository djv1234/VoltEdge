# Shared cluster: method and limits

The shared cluster view schedules several jobs at once on 512 H100 nodes (4,096 GPUs,
7.05 MW at the meter). All jobs share one power limit, 5.29 MW by default.

## What the scheduler decides

For every job and hour, it chooses full speed, a GPU power cap of 500 W or 400 W, or not
running. The rules are:

1. Total load, including idle nodes and restarts, stays under the power limit in every hour.
2. Jobs never use more nodes than the cluster has.
3. A job does no work after its deadline.
4. An inflexible job starts now and is never paused or capped.
5. A job never runs an hour it does not need, even when prices are negative.

If everything fits, the scheduler minimizes cost. If not, priorities are strict: it finishes
as many node-hours of high priority as possible, then medium, then low, and only then
minimizes cost.

A capped job needs more hours to do the same work. The speeds are measured and listed in
[hardware and power scaling](hardware.md#power-capping).

## The example jobs

Names, sizes, and flexibility come from the "90% training" mix in the
[Phoenix field trial](https://arxiv.org/abs/2507.00909), a 32-node cluster, scaled 16 times.

| Tier in the trial | Allowed slowdown | Priority here |
|---|---|---|
| Flex 0 | None | High, inflexible |
| Flex 2 | Up to 25% | Medium |
| Flex 3 | Up to 50% | Low |

**Hours and deadlines are examples.** The paper does not publish them. Mapping tiers to
priorities is also a project choice. The trial used A100 GPUs, not H100.

## The backtest

[Results](backtest/cluster.md) cover 333 batches over three years of CAISO prices. Each
batch submits all eight jobs. The scheduler sees only prices published at that moment, and
its plan is billed at actual prices. One batch every 79 hours spreads submissions evenly
over all hours of the week. Scheduling every hour, as the single-job backtest does, would
take many hours of computing.

The baseline is a queue: every job starts as early as the limits allow, in priority order,
without pausing or capping. It follows the same power limit.

What the results show:

1. **A power limit makes pausing less useful.** Pausing alone saves 21.0% without a limit and
   12.4% at 75%, because fewer jobs fit into the cheap hours.
2. **Power capping recovers most of that.** At 75% it raises savings to 20.4%. The average
   batch then costs $2,392, almost the same as $2,382 for pausing with no limit.
3. **Capping also saves energy.** It uses 89.9 MWh per batch instead of 95.0 MWh, because
   capped GPUs do more work per kWh.

Every batch finished all its work under every policy, so the costs are comparable.

## Solver

HiGHS solves the mixed-integer program, and CBC takes over if HiGHS fails. The solver starts
from the queue schedule. The capped problem starts from the uncapped answer. A solve stops within 0.5% of the best possible cost or
after 5 seconds. With capping at the 75% limit, 231 of 333 backtest plans reached the time
limit. They are valid schedules, on average at most $17.58 above the best possible cost and
$148.42 in the worst case. Savings from capping are therefore slightly understated.

## Limits

1. Cap speeds come from one model on one 4-GPU node. Real jobs will differ.
2. Slower training occupies GPUs for longer. The value of that time is not counted.
3. The 75% limit applies all day. The field trial held its reduction for 3 hours.
4. The model works in whole hours, and the last hour of a job is billed in full.
5. Any free nodes can run any job. Network layout is ignored.
6. All jobs are known at the start. New arrivals and failures are not modeled.
7. Shared cluster schedules are not stored in the database.
8. Prices are wholesale, so demand charges are not included.
