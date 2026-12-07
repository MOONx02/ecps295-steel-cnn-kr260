# KR260 on-board results — CNN HLS opt_v2

Date: 2026-11-17
Board: Xilinx Kria KR260 (ZynqMP), Ubuntu 24.04, hostname `kria`
Design: `cnn_opt_v2` (Lindsay DSE knee; Tae HLS + on-board bring-up)

## Headline numbers (use these in reports)

| Path | Result |
|------|--------|
| CPU float (ARM) | **45.18 ms/image** |
| CPU Q16 (ARM) | **33.13 ms/image** |
| FPGA opt_v2 (measured) | **0.261 ms/image** |
| FPGA accuracy | **12/12 bit-exact** vs golden Q16 logits |
| HLS/RTL projection (opt_v2) | **0.26 ms** (25,920 cycles @ ~100 MHz) |
| Speedup vs CPU Q16 | **~127×** (33.13 / 0.261) |

## Repeatability

- 5 runs × 200 inferences: all **0.261 ms**, 12/12 PASS  
  → `fpga_opt_v2/kr260_fpga_opt_v2_repeat.txt`
- 100 runs × 200 inferences: **100/100 PASS**, min=max=mean **0.261 ms**  
  → `fpga_opt_v2/kr260_fpga_opt_v2_repeat100.csv`  
  → `fpga_opt_v2/kr260_fpga_opt_v2_repeat100.txt`

## Files

```
cpu_baseline/
  kr260_cpu_baseline.txt          # on-board CPU baseline log
fpga_opt_v2/
  kr260_fpga_opt_v2.txt           # single FPGA run (200 timed)
  kr260_fpga_opt_v2_repeat.txt    # 5-run repeatability
  kr260_fpga_opt_v2_repeat100.csv # 100-run table
  kr260_fpga_opt_v2_repeat100.txt # 100-run summary
notes/
  slides.md                       # talk outline (fill measured FPGA ms)
  progress_log.md                 # project log / DSE context
```

## Suggested slide wording

> On KR260, opt_v2 runs in **0.261 ms/image** (n=100 identical runs),
> matching the **0.26 ms** RTL co-sim estimate, and is ~127× faster than
> the on-board Q16 CPU baseline (33.13 ms). All 12 golden samples match
> bit-exactly.

## Credits (as used in slides)

- Tae: model + HLS opt_v2 + board bring-up / measurement
- Lindsay: full DSE (opt_v2 chosen knee)
- Margaret (Xinyu): starter + board support