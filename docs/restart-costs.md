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
| [BootSeer](https://arxiv.org/abs/2507.12619), Section 2 | 11,520 GPUs, production language model job | 4.6 min | Sum of the four reported startup stages, including 3 min 13 s to resume from a checkpoint |
| Same BootSeer paper | 384 machines, multimodal model with a larger checkpoint | 16 min | Sum of the four reported startup stages, including 10 min 12 s to resume |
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

## Power draw during a restart

Measurements agree that a restarting job draws far less than a training job, because the
GPUs mostly wait for files and setup.

| Source | System | Startup power | Training power | Share |
|---|---|---|---|---|
| [LLM-PowerTrace](https://arxiv.org/abs/2610.38315), Figure 2a | 4 H100 GPUs, GPU power only | About 280 W, then about 460 W | About 2,400 W | 12% to 19% |
| [NLR facility study](https://arxiv.org/abs/2604.07345), Figure 4 | 16 nodes with 64 H100 GPUs, CPU and GPU power | About 7 to 12 kW over roughly 3 min | About 36 to 48 kW | 15% to 33% |
| [H100 node study](https://arxiv.org/abs/2412.08602), Table 1 | One 8-GPU H100 server, whole node | 1.86 kW idle, not a startup | 7.92 kW, Llama 2 13B | 23% |

The first two rows are read from published charts, so they are approximate. The third is
an exact table value, but it measures an idle server.

**There is no definitive figure for a large cluster.** The two startup measurements cover
fine-tuning on at most 64 GPUs and exclude cooling, storage, and network equipment. No
source was found that measures the power of a large training job while it restarts.

By the project's rule, the default is therefore **full power, labeled as an adjustable
worst case**. A setting of 33% represents the top of the measured range.

## Proposed range for the next feature

The durations come directly from the table at the top of this page. Using them as low,
middle, and high cases is a proposal for review, not a published finding.

| Case | Time lost per pause | Basis |
|---|---|---|
| Low | 6.5 min | TrainMover: 6.47 min, 8,192 GPUs |
| Middle | 17 min | FFTrainer: about 1,000 s, 128 GPUs. BootSeer's 16 min supports it |
| High | 31 min | Lablup: median of 20 sessions, 504 GPUs |

As a scale check, at the backtest's mean price of $31.86 per MWh, one restart costs:

| Case | Full power (default) | 33% power (measured) |
|---|---|---|
| Low | $3.45 per MW | $1.14 per MW |
| Middle | $9.03 per MW | $2.98 per MW |
| High | $16.46 per MW | $5.43 per MW |

The backtest's break-even for a 6-hour job is $10.58 per MW per pause. Whether pausing
pays can therefore depend on both assumptions, so results should show the whole range.

The value of idle GPUs is a separate setting, because it depends on the owner's hardware
costs.
