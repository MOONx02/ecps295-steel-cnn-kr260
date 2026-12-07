# Design-Space Exploration and Performance Model (draft section for the report)

## Setup
Starting from opt_v2, we swept the parallelism of the two tiled convolution
layers: TN (input channels read per cycle) and TM (output channels updated per
cycle) for conv2 and conv3. conv1 (single input channel, 3x3 sliding window,
72 MACs) and the FC layer (6 MACs) were held fixed. Seven design points were
synthesized with Vitis HLS 2026.1 for the Kria K26 (xck26-sfvc784-2LV-c) at
100 MHz. Every point was first checked bit-exact against the 12 golden samples
(0 mismatches), so the sweep changes only latency and resources, never results.

## Analytical cycle model
Following Zhang et al. [FPGA'15], the compute cycles of a tiled conv layer with
one pixel per clock (II = 1) are

    cycles_layer = ceil(M/TM) * ceil(N/TN) * K^2 * R * C

plus one pooling write-out pass of 260 cycles per (TM x 16x16) tile. The
fixed parts are the image load (4,098), conv1 (4,302) and FC (2,066) cycles.
Summing these predicts total latency within 0.4 % of C-synthesis on all seven
points (Table 1), so the model can be used to choose a design point before
synthesis.

## Results
(Table: dse_table.md; Figures: dse_latency_vs_dsp, dse_layer_breakdown, dse_roofline)

1. Latency falls almost linearly with multipliers until ~460 DSPs, then flattens.
   Doubling conv3 from 16x16 to 16x32 (opt_v2 -> v2_c3double) adds 256 DSPs and
   20 URAM blocks for a 10 % latency gain, because image load + conv1 + FC
   (10.5k cycles) are untouched by conv2/conv3 parallelism. This is Amdahl's law:
   past opt_v2 the serial fraction dominates.
2. The knee is c3_narrow / v2_c3half (332 DSPs, 0.31 ms): 28 % fewer DSPs than
   opt_v2 for 18 % more latency. If DSPs were needed for a second kernel, this is
   the point to fall back to.
3. Balanced parallelism matters: c2_narrow (396 DSPs) is slower than c3_narrow
   (332 DSPs) because conv2 has 4x the output pixels of conv3, so starving conv2
   costs more than it saves.
4. All points sit far to the right of the roofline ridge (CTC ~ 650 op/byte:
   the design reads the 8 KB image once and keeps all weights and activations on
   chip), so the accelerator is compute-bound, not bandwidth-bound; even the
   kernel's narrow 16-bit AXI port (0.2 GB/s) is not the limit.
5. Measured throughput is 16-26 % of each design's own DSP peak. The reason is
   visible in the layer breakdown: layers execute sequentially, so while conv1
   runs only 72 of opt_v2's 460 multipliers are busy, and during image load and
   FC almost none are. The next optimization is therefore not more multipliers but
   layer-level pipelining (HLS DATAFLOW with stream buffers), which would let
   conv1 of image i+1 overlap conv2/conv3 of image i and raise utilization toward
   the orange roof.

## Takeaway
opt_v2 (8x16 / 16x16, 460 DSPs, 25.9k cycles = 0.26 ms, 20.6 GOP/s) is the
right point on this curve: it is the last design where added DSPs still buy a
proportional latency reduction, it fits comfortably (37 % DSP, 42 % URAM, 5 %
BRAM), and the analytical model reproduces its latency to 0.4 %.
