# Low-Latency Tiled CNN Accelerator on the KR260

**ECPS 295 Final Project** — Tae Moon, Lindsay Li, Xinyu Yao (UC Irvine, Fall 2026)

Six-class NEU-CLS steel surface defect CNN, 16-bit fixed-point, Vitis HLS → AMD Kria KR260.

| Path | Result |
|------|--------|
| FPGA `opt_v2` (board, *n*=100) | **0.261 ms/image**, 12/12 bit-exact |
| CPU Q16, 1× A53 `-O2` | 33.13 ms |
| CPU Q16, 4× `-O3`+NEON | 2.89 ms (**11×** slower than FPGA) |
| Energy (SOM rail) | **0.87 mJ/image** FPGA vs 154 mJ float C |

Report PDF: [`report/ECPS295_Final_Report.pdf`](report/ECPS295_Final_Report.pdf)  
LaTeX source: [`report/report.tex`](report/report.tex)

---

## Repository layout

```
train/               PyTorch train/quantize/export + model.pt
hls/                 HLS C++ (baseline, opt_v1, opt_v2, opt_v3), TB, weights, TCL
export/              Golden .bin fixtures (12 images × layers) + quant config
board/
  fpga_test_cnn.c    KR260 host (PS↔PL)
  cpu_baseline/      Bit-exact C reference + OpenMP multi-core harness
  scripts/           Run / overlay / power helpers
results/
  kr260/             Shared board logs (FPGA 100-run CSV, CPU baseline)
  fpga/ cpu/ power/  Extra measurement dumps
dse/                 Design-space exploration notes + figures
report/              ACM paper (tex, bib, figures, PDF)
```

**Not included** (too large / regenerable): full Vivado projects, HLS `.autopilot` trees, bitstreams. Rebuild with the TCL scripts below, or use your local `cnn_opt_v2` Kria app package if you already built it.

---

## Quick CPU check (no Vitis)

```bash
cd hls
# Needs g++ and the export/ folder (sibling of hls/, or pass path)
g++ -O2 -std=c++14 -o cnn_tb cnn_tb.cpp cnn.cpp weights.c
./cnn_tb ../export          # expect 12/12, 0 mismatches

g++ -O2 -std=c++14 -DCNN_FUSED_POOL -o cnn_tb_v2 cnn_tb.cpp cnn_opt_v2.cpp weights.c
./cnn_tb_v2 ../export
```

On-board Arm bit-exact reference:

```bash
cd board/cpu_baseline
# On KR260 (or cross-compile aarch64):
make test_ref            # or gcc … as in Makefile
./test_ref artifacts/export
# Multi-core + NEON:
make test_ref_mt
OMP_PROC_BIND=close OMP_PLACES=cores ./test_ref_mt artifacts/export 400
```

---

## Vitis HLS (2026.1)

```bat
call C:\AMDDesignTools\2026.1\Vitis\settings64.bat
cd hls
vitis-run --mode hls --tcl run_hls.tcl      rem baseline + opt_v1
vitis-run --mode hls --tcl run_hls_v2.tcl   rem opt_v2 (+ co-sim / impl as scripted)
```

`opt_v2` target: ~25,920 cycles @ 100 MHz ≈ 0.26 ms (matches board 0.261 ms).

---

## KR260 board

1. Load overlay: `sudo xmutil loadapp cnn_opt_v2`
2. Run host: build/run `board/fpga_test_cnn.c` (see `board/SETUP.md` if present)
3. Repeatability scripts: `board/scripts/run_fpga_repeat100.sh`
4. Power recipe: `results/power/kr260_power_recipe.txt`

Headline logs live under `results/kr260/`.

---

## Citation / course use

This repository is the source + results package for the ECPS 295 final report.
Include the repo URL in your submission alongside the PDF (and a short demo video for KR260 extra credit if you record one).
