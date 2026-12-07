# Measured results (KR260)

## FPGA `opt_v2`

| Metric | Value | Source |
|--------|-------|--------|
| Latency | **0.261 ms/image** | `kr260/fpga_opt_v2/kr260_fpga_opt_v2_repeat100.txt` |
| Repeatability | 100/100 PASS, min=max=mean | same |
| Correctness | 12/12 golden, 0 mismatches | same |
| HLS/RTL projection | 0.26 ms (25,920 cycles @ 100 MHz) | report / DSE |

## CPU (same Q16 math)

| Config | ms/image | vs FPGA |
|--------|----------|---------|
| 1× A53 `-O2` float | 45.18 | 173× |
| 1× A53 `-O2` Q16 | 33.13 | 127× |
| 1× `-O3`+NEON Q16 | 11.13 | 43× |
| 4× OpenMP+NEON Q16 | **2.89** | **11×** |

Multi-core detail: `cpu/mt_results.txt`

## Power / energy (SOM INA260 + platformstats)

| Mode | Power | Energy/image |
|------|-------|--------------|
| Idle | 3.16 W | — |
| FPGA busy | 3.32 W | **0.87 mJ** |
| CPU busy (float `-O2`) | 3.41 W | 154 mJ |

Details: `power/kr260_power_fillin.txt`
