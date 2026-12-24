# Restart cost evidence

VoltEdge needs a cost for pausing and resuming a training job. This page records what
published sources support. It feeds the next feature and changes nothing in the
current backtest.

**No published source was found that measures restart costs at a California data
center.** The figures below come from other clusters. Any default built on them is an
assumption and must be labeled as one.

## Measured or reported restart times

| Source | Cluster | Time | What it covers |
|---|---|---|---|
| [TrainMover](https://arxiv.org/abs/2412.12636), Table 1 | 8,192-GPU production job at an unnamed large cloud provider | 6.47 min | Stop, reschedule, and initialize, including checkpoint loading. Reported by the provider to the authors |
| [FFTrainer](https://arxiv.org/abs/2512.03644) | 128 GPUs, commodity network | About 1,000 s (17 min) | Job recovery before the authors' improvements |
| [Lablup technical report](https://arxiv.org/abs/2605.09370), Section 4.2 | 504 NVIDIA B200 GPUs, 102-billion-parameter model | Median 31 min, mean 33 min, 20 sessions | Loading the checkpoint and datasets at startup |
| Same Lablup report | Same cluster | 18.0 to 31.7 s | Saving one checkpoint |

The Lablup data was collected from August through December 2025, which falls inside the
backtest window. These are failure recoveries and session starts. A planned pause can
save a checkpoint first, so it should lose less work than a failure.

## The closest link to California

The [Phoenix field demonstration](https://arxiv.org/abs/2507.00909) ran on 256 GPUs in
Arizona. It reenacted a synthetic event based on CAISO's August 2020 load shed. Its
authors treated checkpointing overhead as negligible because demand response events are
infrequent and training jobs run for days. That reasoning does not carry over to
VoltEdge, which may pause a short job more than once a day.

## Proposed range for the next feature

These values are proposals for review, not findings:

| Case | Time lost per pause | Basis |
|---|---|---|
| Low | 6.5 min | TrainMover, rounded |
| Middle | 17 min | FFTrainer, rounded |
| High | 31 min | Lablup median |

Lost time should become extra energy at a chosen fraction of full power, priced at the
hour in which the restart happens. None of these sources gives power draw during a
restart, so that fraction must be a visible setting. The value of idle GPUs is a
separate setting, because it depends on the owner's hardware costs.
