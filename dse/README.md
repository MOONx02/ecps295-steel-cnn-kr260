# Design-space exploration (DSE)

Sweep of the conv2 / conv3 parallelism (TN input channels × TM output channels
per clock) on top of `hls/cnn_opt_v2.cpp`, with an analytical cycle model that
predicts synthesis latency within 0.4% on every point.

## What is here

| File | Contents |
|---|---|
| `dse/dse_results.csv` | The 7 design points: TN×TM per layer, model vs. synthesized cycles, latency, DSP / BRAM / URAM / LUT / FF (Vitis HLS 2026.1, xck26, 100 MHz) |
| `dse/dse_table.md` | Same table in Markdown, plus work per image (2,666,496 MACs) and DRAM traffic (8,204 B) |
| `dse/dse_section.md` | Draft of the DSE / roofline section used in the report |
| `dse/dse_latency_vs_dsp.{png,pdf}` | Figure 3 of the report: latency vs. DSPs, model line + synthesis dots |
| `dse/dse_layer_breakdown.{png,pdf}` | Cycles per stage for each design point |
| `dse/dse_roofline.{png,pdf}` | Roofline: all points at ≈650 ops/byte, compute-bound, 22% of own DSP peak |
| `regen_fig_dse.py` | Regenerates the latency-vs-DSP figure from the CSV |

## Cycle model

For each tiled layer:

    cycles = ceil(M / TM) · ceil(N / TN) · K² · R · C

plus one pooling write-out pass per tile and the fixed cost of the image load
(4,098), conv1 (4,302) and FC (2,066) cycles. opt_v2: model 25,834 vs.
co-simulation 25,920.

## Design points

| Point | conv2 TN×TM | conv3 TN×TM | DSP | Cycles | ms |
|---|---|---|---|---|---|
| small | 4×8 | 8×8 | 172 | 69,018 | 0.690 |
| mid_low | 8×8 | 8×8 | 204 | 50,586 | 0.506 |
| v2_c3half | 8×16 | 16×8 | 332 | 31,062 | 0.311 |
| c3_narrow | 8×16 | 8×16 | 332 | 30,542 | 0.305 |
| c2_narrow | 4×16 | 16×16 | 396 | 35,148 | 0.351 |
| **opt_v2** | 8×16 | 16×16 | 460 | 25,932 | 0.259 |
| v2_c3double | 8×16 | 16×32 | 716 | 23,357 | 0.234 |

Takeaways: latency falls almost linearly up to 460 DSPs, then flattens
(doubling conv3 adds 256 DSPs for ~10%); starving conv2 (c2_narrow) costs more
than it saves because conv2 has 4× the pixels of conv3; opt_v2 is the last
point where extra DSPs pay off.

## Reproducing the sweep

The sweep source is `cnn_dse.cpp`, a copy of `cnn_opt_v2.cpp` that takes
`-DCONV2_TN -DCONV2_TM -DCONV3_TN -DCONV3_TM` as compile flags. Each point was
checked bit-exact against the 12 golden samples with g++ before synthesis:

    g++ -O2 -DCONV2_TN=8 -DCONV2_TM=16 -DCONV3_TN=16 -DCONV3_TM=16 \
        -o tb cnn_tb.cpp cnn_dse.cpp weights.c && ./tb export

Then `run_dse.tcl` synthesizes every line of `design_points.txt` as its own
solution, and `collect_dse.py` parses the reports into `dse_results.csv`:

    vitis-run --mode hls --tcl run_dse.tcl    # ~1-2 min per point
    python collect_dse.py
    python regen_fig_dse.py
