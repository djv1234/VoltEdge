# Hardware and power scaling

VoltEdge turns a number of nodes or racks into load at the electricity meter:

```
IT load    = units x rated power per unit
meter load = IT load x PUE
```

The default is 32 H100 nodes: 256 GPUs, 326.4 kW of IT load, and 440.6 kW at the meter.

## Profiles

| Profile | GPUs per unit | Rated IT power | Default PUE | Source for the power rating |
|---|---|---|---|---|
| DGX/HGX H100 or H200 | 8 per node | 10.2 kW | 1.35 | [NVIDIA](https://docs.nvidia.com/dgx-superpod/design-guides/dgx-superpod-data-center-design-h100/latest/planning.html) |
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

## Known simplifications

1. Ratings are maximums. One 8-GPU H100 server
   [measured 7.92 kW](https://arxiv.org/abs/2412.08602) during Llama 2 training, 78% of its
   10.2 kW rating. Dollar amounts are therefore on the high side.
2. Idle power is 23% of training power for every profile. It was measured on one H100
   server (1.86 kW idle, 7.92 kW training). No idle measurement was found for B200, GB200,
   or GB300. Applied to the 10.2 kW rating it gives 2.35 kW, above the measured 1.86 kW.
3. PUE is the same whether the cluster is training or idle.
