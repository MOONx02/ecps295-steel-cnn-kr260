# Slide content — NEU steel-defect CNN on the KR260

One section per slide: **title**, what goes **on the slide**, a suggested
**visual**, and **notes** for what to say. Numbers come from
`progress_log.md`; update them there first. `[brackets]` = fill in.

**Chosen design for the talk/report: opt_v2** (Lindsay's DSE knee). Charts
live in `presentation/dse/`. opt_v3 is backup only.

---

## 1. Title

**On the slide**
- FPGA Acceleration of a Steel-Defect Classifier on the Kria KR260
- ECPS 295 — [team names] — [date]

**Visual:** one NEU sample image per class in a row (6 thumbnails).

---

## 2. Problem and goal

**On the slide**
- Classify surface defects on hot-rolled steel from grayscale images
- 6 defect classes: crazing, inclusion, patches, pitted surface,
  rolled-in scale, scratches
- Goal: run a small CNN on the KR260 FPGA, much faster than on a CPU,
  with no accuracy loss from fixed-point hardware

**Notes:** Inspection lines need fast, low-power classification at the
camera, which is why an FPGA and not a GPU server.

---

## 3. Team and workflow

**On the slide**
- Model, training, quantization, golden test data — Tae
- HLS accelerator (opt_v2; baseline / opt_v1 on 2026.1) — Tae
- Design-space exploration (sweep, figures, analysis) — Lindsay
- HLS starter (baseline / opt_v1 templates) + board / platform — Margaret (Xinyu)
- Flow: PyTorch → 16-bit fixed point → C reference → Vitis HLS → Vivado → board

**Visual:** left-to-right pipeline diagram of the flow above, with each
person's name under their stage.

---

## 4. Dataset and model

**On the slide**
- NEU-CLS: 1,800 images, 300 per class, resized 200×200 → 64×64
- Stratified split: 1,440 train / 360 test (seed 295)
- Network: conv 3×3 (8) → pool → conv 3×3 (16) → pool → conv 3×3 (32)
  → pool → fully connected 2048 → 6
- Trained 30 epochs, Adam, lr 0.001, batch 32

**Visual:** block diagram of the layers with feature-map sizes
(1×64×64 → 8×32×32 → 16×16×16 → 32×8×8 → 6).

**Notes:** Deliberately small network so the whole thing fits on chip with
no external memory traffic between layers.

---

## 5. Quantization: 16-bit keeps full accuracy

**On the slide**

| Precision | Test accuracy | Change |
|---|---|---|
| float32 | 95.56% | — |
| 16-bit fixed | 95.56% | 0.00 pp |
| 8-bit fixed | 90.56% | −5.00 pp |

- 16-bit chosen for hardware; 8-bit misses the ~1-point goal
- Scales calibrated on training images only

**Notes:** Mention the exact rounding contract (round-half-up, saturate,
one rounding per output) — it's what makes the hardware bit-exact.

---

## 6. Verification approach

**On the slide**
- Golden output files from Python for every layer, 12 test images
  (2 per class)
- Testbench feeds each layer the golden input and compares every value
  bit-for-bit
- Merged conv+pool stages checked directly against golden pool outputs
- Also checked in C/RTL co-simulation (the generated hardware, simulated)

**Visual:** small diagram: golden files → testbench → each layer → compare
→ "0 mismatches".

**Notes:** Feeding golden inputs per layer means a bug can't hide behind
or cascade into later layers.

---

## 7. Baseline HLS design

**On the slide**
- Plain C loops, no optimization directives
- 2,549,799 cycles = 25.5 ms per image at 100 MHz
- Small: 90 BRAM (31%), 12 DSP
- Correct (12/12, 0 mismatches) but uses ~1 multiplier at a time

**Notes:** This is the reference point for every speedup number.

---

## 8. opt_v1: tiled, parallel convolution

**On the slide**
- Loop tiling after Zhang et al. (FPGA '15): many multipliers working in
  parallel, one pixel per clock
- 69,809 cycles = 0.70 ms → 36.5× faster than baseline
- **Problem: 362 BRAM = 125% of the chip — does not fit**
- Cause: each conv layer had its own 64-bit accumulator buffer (160 BRAM),
  and every channel had its own partly-empty memory

**Visual:** bar chart of opt_v1 BRAM by buffer, with a red line at 100%.

---

## 9. opt_v2: what we changed

**On the slide**
1. conv1 as a 3×3 sliding window: 72 multiplies per clock
2. Max pooling merged into each conv's output stage
3. conv2 and conv3 share one accumulator buffer
4. Big buffers moved to URAM; channels packed into wide words
5. Bias loaded on the first pass (no separate init step)

**Notes:** Pooling after rounding is exact because ReLU and rounding never
change which value is largest. Sharing the accumulator is safe because
conv2 and conv3 never run at the same time.

---

## 10. Results: speed

**On the slide**

| Design | Cycles | Time | vs baseline |
|---|---|---|---|
| baseline | 2,549,799 | 25.5 ms | 1× |
| opt_v1 | 69,809 | 0.70 ms | 36.5× |
| **opt_v2** | **25,920** | **0.26 ms** | **98.4×** |

- opt_v2 cycles measured in RTL co-simulation, the same on all 12 images

**Visual:** bar chart, log scale on the time axis.

---

## 11. Results: resources and timing (opt_v2, after place and route)

**On the slide**

| Resource | Used | Share of chip |
|---|---|---|
| LUT | 20,626 | 18% |
| FF | 13,774 | 6% |
| DSP | 460 | 37% |
| BRAM | 13 | 9% |
| URAM | 27 | 42% |

- Meets 100 MHz: 9.13 ns achieved vs 10 ns required
- BRAM 125% → 9%: fits with plenty of room

**Notes:** Critical path is conv3's adders into the accumulator URAM; 70%
of it is routing delay.

---

## 12. Where the time goes

**On the slide**

| Stage | opt_v1 | opt_v2 |
|---|---|---|
| copy image on chip | 4,098 | 4,098 |
| conv1 + pool1 | 46,283 | 4,302 |
| conv2 + pool2 | 11,603 | 10,301 |
| conv3 + pool3 | 5,735 | 5,147 |
| fully connected | 2,066 | 2,066 |

**Visual:** use `dse/dse_layer_breakdown.png` (Lindsay) — or a stacked bar
of the table above.

**Notes:** conv1 was the bottleneck in v1; in v2, conv2 is the largest stage.
Fixed overhead (copy + conv1 + FC ≈ 10.5k cycles) limits further DSP gains.

---

## 13. Design-space exploration

**On the slide**
- Swept conv2/conv3 tiling (TN×TM); conv1 and FC fixed
- 7 points, all bit-exact on the 12 golden samples
- Analytical cycle model matches synthesis within **0.4%** on every point

**Visual:** `dse/dse_latency_vs_dsp.png` — latency vs DSP count, mark
**opt_v2** as the chosen point.

**Notes (Lindsay's takeaways):**
- Latency falls almost linearly with DSPs until ~460, then flattens
- Doubling conv3 (v2 → v2_c3double) adds 256 DSPs for only ~10% speedup
  (Amdahl: serial fraction dominates)
- **opt_v2 is the last point where extra DSPs still buy proportional speedup**

---

## 14. Why not more multipliers? (roofline)

**On the slide**
- Design is **compute-bound**, not bandwidth-bound (CTC ≈ 650 op/byte:
  image read once; weights and activations stay on chip)
- Measured throughput is only ~22% of the design's own DSP peak
- Cause: layers run **sequentially** — while conv1 runs, most of the 460
  multipliers sit idle

**Visual:** `dse/dse_roofline.png`

**Notes:** Natural next step / future work: layer-level DATAFLOW so conv1
of image *i+1* overlaps conv2/conv3 of image *i*.

---

## 15. CPU vs FPGA  *(fill in after the board run)*

**On the slide**
- KR260 ARM CPU, plain C: **45.18 ms/image** (float), **33.13 ms/image** (16-bit)
- KR260 FPGA, opt_v2: 0.26 ms compute; [__ ms measured on board]
- Speedup vs Q16 CPU (compute only): **~127×** (33.13 / 0.26)

**Notes:** CPU timing per DIRECTIONS step 5 (`./test_ref artifacts/export 200`,
3 runs). Don't use laptop numbers here.

---

## 16. Lessons learned

**On the slide**
- Memory layout, not arithmetic, was the limiting factor in opt_v1
- Bit-exact golden files per layer made every optimization safe to try
- Synthesis estimates ≠ final results: LUT 42% estimated vs 18% after
  place and route; timing only proven after routing
- A simple cycle model predicted the DSE sweep to within 0.4%
- Past opt_v2, more DSPs hit diminishing returns; utilization is limited
  by sequential layers

---

## 17. Next steps

**On the slide**
- Run on the board: Vivado block design, bitstream, PYNQ host code,
  confirm 12/12
- Measure CPU baseline, on-board latency, and power
- Future: layer-level DATAFLOW / pipelining across images (raise DSP util.)
- 40-bit accumulator (pending sign-off): fewer LUTs, shorter critical path
- 8-bit version as future work (needs better quantization first)

---

## Backup slides (optional)

- **Fixed-point formats:** Q-format table from `quant_results.md`
- **opt_v2 memory map:** which buffer is in BRAM vs URAM, and its size
- **DSE table:** `dse/dse_table.md` (all 7 points)
- **Reproducing the results:** `vitis-run --mode hls --tcl run_hls_v2.tcl`
  (about 30 minutes including implementation)
- **opt_v3 (not in main talk):** same 460 DSPs, 20,750 cycles via direct AXI
  read + double-buffered tile drain; kept as code (`cnn_opt_v3.cpp`) but we
  report **opt_v2** as the chosen design point from the DSE
