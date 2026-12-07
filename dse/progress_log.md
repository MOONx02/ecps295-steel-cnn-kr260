# ECPS 295 — NEU steel-defect CNN on KR260: progress log

Source of truth for the slides. When a number changes, update it here first,
then the slide. Each number lists the file it came from.

---

## Current numbers (as of 2026-11-12)

### Model and accuracy (Tae, Week 1)
- Dataset: NEU-CLS, 1,800 grayscale images, 6 defect classes (300 each), no
  defect-free class. 200x200 BMP resized to 64x64 (bilinear), pixel/255.
- Split: stratified 1,440 train / 360 test, seed 295. Calibration uses training
  images only.
- Network: 1x64x64 -> conv1 3x3 (8) -> pool -> conv2 3x3 (16) -> pool ->
  conv3 3x3 (32) -> pool -> FC 2048->6. ReLU after each conv.
- Training: 30 epochs, Adam, lr 1e-3, batch 32, final epoch kept.

| Mode | Test accuracy | vs float |
|---|---|---|
| float32 | 95.56% (344/360) | — |
| 16-bit fixed | 95.56% (344/360) | +0.00 pp |
| 8-bit fixed | 90.56% (326/360) | −5.00 pp (misses the ~1 pp goal) |

Source: `ecps295_cnn\artifacts\quant_results.md`, `history.json`

### FPGA accelerator (Vitis HLS 2026.1, xck26-sfvc784-2LV-c, 100 MHz)

| Design | Cycles | Time @100 MHz | Speedup vs baseline | BRAM | URAM | DSP | Fits? |
|---|---|---|---|---|---|---|---|
| baseline (no pragmas) | 2,549,799 | 25.5 ms | 1x | 90 (31%) | 0 | 12 | yes |
| opt_v1 (tiled conv) | 69,809 | 0.70 ms | 36.5x | 362 (125%) | 0 | 398 (31%) | **no** (BRAM) |
| opt_v2 | 25,920 | 0.26 ms | 98.4x | 13 of 144 (9%) | 27 (42%) | 460 (37%) | yes, timing met |
| opt_v3 | **20,750** | **0.21 ms** | **122.9x** | 45 of 144 (31%) | 34 (53%) | 460 (37%) | **yes, timing met** |

- baseline / opt_v1: HLS synthesis estimates. opt_v2/opt_v3: cycles measured
  in C/RTL co-simulation, resources and timing after Vivado place and route.
- BRAM units differ: HLS reports 18 Kb halves (baseline 90, v1 362, v2 16 of 288);
  Vivado reports 36 Kb blocks (v2 13 of 144).
- Margaret's 2025.1 runs: baseline 2,555,437, opt_v1 69,825 cycles; same
  BRAM/DSP. Differences come from the tool version.

Sources: `cnn_base\baseline\syn\report\csynth.rpt`,
`cnn_opt\opt_v1\syn\report\csynth.rpt`,
`cnn_opt2\opt_v2\sim\report\cnn_inference_cosim.rpt`,
`cnn_opt2\opt_v2\impl\report\verilog\cnn_inference_export.rpt`

### opt_v2 post-implementation detail
- LUT 20,626 (18%), FF 13,774 (6%), DSP 460 (37%), BRAM 13 (9%), URAM 27 (42%)
- Clock: 10 ns required, 9.127 ns achieved, slack +0.873 ns.
- Critical path: conv3 multiply-add -> shared accumulator URAM; 70% of the
  delay is routing.

### opt_v3 post-implementation detail
- LUT 26,523 (23%), FF 21,761 (9%), DSP 460 (37%), BRAM 45 (31%), URAM 34 (53%)
- Clock: 10 ns required, 9.225 ns achieved, slack +0.775 ns.
- Same multipliers as opt_v2; the extra memory is the second accumulator
  buffer (URAM) and p2/p3 split into one BRAM per channel.

Sources: `cnn_opt3\opt_v3\sim\report\cnn_inference_cosim.rpt`,
`cnn_opt3\opt_v3\impl\report\verilog\cnn_inference_export.rpt`

### Where the time goes (cycles)

| Stage | opt_v1 | opt_v2 | opt_v3 |
|---|---|---|---|
| copy input image on chip | 4,098 | 4,098 | 0 (read directly) |
| conv1 + pool1 | 45,257 + 1,026 | 4,302 (merged) | 4,311 |
| conv2 + pool2 | 11,345 + 258 | 10,301 (merged) | 9,484 |
| conv3 + pool3 | 5,669 + 66 | 5,147 (merged) | 4,876 |
| fc | 2,066 | 2,066 | 2,066 |

Source: per-module rows of each `csynth.rpt`

### Verification status
- C simulation, all three designs: 12/12 samples correct, 0 mismatches at
  every layer against Tae's golden files.
- opt_v2 adds a direct check of the merged conv+pool path (conv1_pool,
  conv2_pool, conv3_pool vs golden pool1/2/3): 0 mismatches, 12 samples.
- opt_v2 C/RTL co-simulation: PASS, 25,920 cycles on every sample.
- opt_v3 C/RTL co-simulation: PASS, 20,750 cycles on every sample.
- Not yet: run on the KR260 board.

---

## What changed from opt_v1 to opt_v2 (slide material)
1. **conv1 as a sliding window.** One input channel, so a 3x3 window over a
   2-row line buffer computes all 9 taps x 8 outputs (72 MACs) per clock.
   45,257 + 1,026 (pool) -> 4,302 cycles.
2. **Pooling merged into each conv's output stage.** The full-size conv outputs
   are never stored. Exact, because ReLU and rounding don't change which value
   is largest.
3. **conv2 and conv3 share one accumulator buffer.** They never run at the
   same time; each tile's first pass loads the bias.
4. **URAM for the big buffers, channels packed into wide words.** 64-bit
   accumulators fit the 72-bit URAM word. Packing (ARRAY_RESHAPE) instead of
   one memory per channel stopped wasting partly-filled blocks.
5. **Bias loaded on the first tap**, removing a separate init pass per tile.
6. **p3 buffer made dual-port** so conv3's half-word writes keep one pixel per
   clock.

Biggest finding: in opt_v1, the 64-bit accumulator tiles alone used 160 of
362 BRAM, because each conv layer had its own copy.

## What changed from opt_v2 to opt_v3 (slide material)
1. **conv1 reads the image straight from the AXI port** in raster order, as
   one 4,096-word burst. The 4,098-cycle on-chip copy is gone.
2. **Double-buffered accumulator for conv2/conv3.** While one tile is computed
   into one buffer, the previous tile's ReLU + requant + pool runs from the
   other buffer during the first tap pass. Only the last tile has a separate
   256-cycle write-out.
3. **p2/p3 split into one BRAM per channel** (instead of wide URAM words), so
   the write-out can store 16 channels per clock from inside the conv loop.
- No extra multipliers (DSP stays at 460). Cost: +7 URAM, +32 BRAM, +6K LUT.
- Pitfall found: C simulation passed but RTL co-simulation failed. HLS flattened
  the tile loops into the pipeline, and the "which buffer / which tile to write
  out" flags updated after each tile came out wrong in RTL. Fixed by computing
  them from the loop indices instead. Lesson: co-simulation is required, not
  optional.

---

## Open items / next steps
- [x] KR260 ARM CPU baseline timing (DIRECTIONS step 5): on-board Ubuntu
      24.04 aarch64, static `test_ref`, 200 repeats of first image:
      **float 45.180 ms/image**, **Q16 33.132 ms/image**; 12/12 PASS,
      Q16 exact. Saved on board as `~/kr260_cpu_baseline.txt`.
- [ ] Board integration (Margaret / Xinyu): Vivado block design with the
      Zynq PS, bitstream, PYNQ host code, check 12/12 on the board.
- [ ] Measured on-board latency and power.
- [x] Speedup: conv1 reads the input directly (opt_v3).
- [x] Speedup: overlap tile write-out with compute (opt_v3).
- [ ] Speedup: more multipliers in conv2 (largest stage, 9,484 cycles).
      Watch timing slack (0.78 ns in opt_v3).
- [ ] 40-bit accumulator — waiting on Margaret's sign-off; would also shorten
      the critical path.
- [ ] 8-bit version is future work (accuracy −5 pp).

---

## Log

### 2026-11-11
- Reproduced Margaret's baseline and opt_v1 on Vitis 2026.1 (installed at
  `C:\AMDDesignTools\2026.1`). Command is now
  `vitis-run --mode hls --tcl <script>` (no `vitis_hls`). Results match hers:
  identical BRAM/DSP, cycles within 0.25%.
- Found opt_v1 does not fit: 362 BRAM = 125%.
- Built opt_v2 (`cnn_opt_v2.cpp`, `run_hls_v2.tcl`): 25,920 cycles, fits,
  timing met at 100 MHz, bit-exact.
- Added the merged conv+pool check to `cnn_tb.cpp` (behind `CNN_FUSED_POOL`,
  so baseline/opt_v1 builds are unchanged).

### 2026-11-12
- Ran Lindsay's design-space sweep (`hls_dse`); fixed two 2026.1 script
  issues and the p2 II=2 issue; results sent.
- Built opt_v3 (`cnn_opt_v3.cpp`, `run_hls_v3.tcl`; opt_v2 left as is):
  20,750 cycles in co-simulation (20% fewer than opt_v2), timing met at
  100 MHz (9.225 ns), bit-exact on all 12 samples.
- Full flow: `set HLS_FULL=1&& vitis-run --mode hls --tcl run_hls_v3.tcl`
  (without HLS_FULL it runs only csim + csynth).

### 2026-11-16
- Lindsay's DSE figures + draft section received (`dse_figures.zip`).
  Copied into `presentation/dse/`. **Presentation/report lead with
  opt_v2** (her recommended knee); her charts used on slides 12–14.
  opt_v3 stays in the repo as backup, not the headline result.
- Ownership for slides: Tae = model + HLS accelerator (opt_v2);
  Lindsay = full DSE credit (including overlapping run/analysis work);
  Margaret (Xinyu) = HLS starter + board.
