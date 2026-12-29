# Hardware and power scaling

VoltEdge turns a number of nodes or racks into load at the electricity meter:

```
IT load    = units x rated power per unit
meter load = IT load x PUE
```

Both defaults use H100 nodes, because their power data is the most complete:

| Default | Nodes | GPUs | IT load | Meter load at full speed |
|---|---|---|---|---|
| One job | 32 | 256 | 326.4 kW | 440.6 kW |
| Shared cluster, small | 128 | 1,024 | 1.31 MW | 1.76 MW |
| Shared cluster, medium | 256 | 2,048 | 2.61 MW | 3.53 MW |
| Shared cluster, default | 512 | 4,096 | 5.22 MW | 7.05 MW |

Any other number of nodes can be entered.

## Profiles

| Profile | GPUs per unit | Rated IT power | Default PUE | Source for the power rating |
|---|---|---|---|---|
| DGX/HGX H100, DGX/HGX H200 | 8 per node | 10.2 kW | 1.35 | [NVIDIA](https://docs.nvidia.com/dgx-superpod/design-guides/dgx-superpod-data-center-design-h100/latest/planning.html) |
| DGX/HGX B200 | 8 per node | 14.3 kW | 1.35 | [NVIDIA](https://www.nvidia.com/en-gb/data-center/dgx-b200/) |
| GB200 NVL72 | 72 per rack | 120 kW | 1.15 | Secondary sources only. Some report 130 to 132 kW |
| GB300 NVL72 | 72 per rack | 135 kW, 155 kW peak | 1.15 | [Lenovo](https://lenovopress.lenovo.com/lp2357-lenovo-nvidia-gb300-nvl72-rack-scale-ai). HPE lists a nominal 132 kW |

The PUE values were chosen by the project owner. They fall within commonly published
ranges, but PUE depends on the building and the weather, so it is a setting. A
liquid-cooled B200 cluster should use a value near 1.15.

## What scales linearly and what does not

**Power: linear.** The [NLR facility study](https://arxiv.org/abs/2604.07345) measured
language model and image model training on 2, 4, 8, and 16 H100 nodes and found that
average power scaled linearly with the number of nodes. VoltEdge extends that line to
larger clusters. This is an extrapolation: 256 GPUs is four times the largest cluster in
the study.

**Restart time: not linear.** Published times do not follow the GPU count. An 11,520-GPU
job restarted in 4.6 minutes, while a 504-GPU cluster took 31. Checkpoint size and
storage speed matter more. VoltEdge therefore scales restart *power* with the cluster and
keeps restart *time* as a separate setting. See
[Restart cost evidence](restart-costs.md).

**Training speed: not linear, and not modeled.** The same job needs fewer hours on newer
hardware. The user enters the hours, so results for different hardware do not describe
equal amounts of computing.

## Power capping

Operators can lower a GPU's power limit with `nvidia-smi -pl`. Training slows down, but by
less than the power falls. [Mayr et al.](https://arxiv.org/abs/2603.16164), Table 4,
measured Llama 3 8B pre-training at several limits:

| GPU limit | H100 speed | H200 speed | Node power, calculated |
|---|---|---|---|
| 700 W, no cap | 100% | 100% | 100% (10.2 kW) |
| 500 W | 91.5% | 83.1% | 84.3% (8.6 kW) |
| 400 W | 82.1% | 65.3% | 76.5% (7.8 kW) |
| 300 W, not offered | 59.4% | 41.8% | 68.6% (7.0 kW) |

Speeds are measured. Node power is calculated: the eight GPUs drop to the cap, and the
other 4.6 kW of the node keeps its full rating. VoltEdge does not offer 300 W, because
training slows by more than the node's power falls.

On an H200, both caps slow training by more than the node's power falls, so capping helps
less than on an H100. No cap measurements were found for B200, GB200, or GB300, so capping
is not available for them.

The measurements come from one model on one 4-GPU node. Applying them to other models and
to jobs with hundreds of GPUs is an assumption. The
[Phoenix field trial](https://arxiv.org/abs/2507.00909) also found that the slowdown
depends on the workload, and that pre-training of its MPT models was more sensitive than
fine-tuning.

## Known simplifications

1. Ratings are maximums. One 8-GPU H100 server
   [measured 7.92 kW](https://arxiv.org/abs/2412.08602) during Llama 2 training, 78% of its
   10.2 kW rating. Dollar amounts are therefore on the high side.
2. Idle power is 23% of training power for every profile. It was measured on one H100
   server (1.86 kW idle, 7.92 kW training). No idle measurement was found for B200, GB200,
   or GB300. Applied to the 10.2 kW rating it gives 2.35 kW, above the measured 1.86 kW.
3. PUE is the same whether the cluster is training or idle.
