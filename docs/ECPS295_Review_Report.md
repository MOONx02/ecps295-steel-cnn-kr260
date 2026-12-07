# ECPS 295 Final Project — Review Report

**Project:** A Low-Latency Tiled CNN Accelerator on the KR260 FPGA for Real-Time Steel Surface Defect Inspection  
**Authors:** Tae Moon, Lindsay Li, Xinyu Yao  
**Reviewed:** 2026-12-06  
**Artifacts reviewed:** `ECPS295_Final_Report.pdf`, `ECPS295_Final_Report_overleaf.zip`, `ecps295-steel-cnn-kr260.zip` / project tree

---

## 1. Overall verdict

The final report is **strong and submission-ready after recompiling the PDF**. Technical claims are consistent with board logs, DSE CSV, quantization config, and the `opt_v2` HLS source. The story (tiling → BRAM blow-up → memory-first redesign → validated cycle model → measured KR260 results) is clear and well supported.

Two concrete report issues were found and **fixed in the Overleaf/source packages**. A few package gaps remain optional. The on-disk PDF is still the pre-fix build and must be regenerated from the updated Overleaf zip.

---

## 2. What was checked

| Area | Sources |
|------|---------|
| Report text & tables | `report.tex`, compiled PDF (4 pages) |
| Figures | `fig_neu.png`, `fig_tiled.png`, `fig_dse.png` |
| Measured FPGA latency | `results/fpga/kr260_fpga_opt_v2_repeat100.txt` (100×200) |
| CPU baselines | `results/fpga/kr260_cpu_baseline.txt`, `results/cpu/mt_results.txt` |
| Power / energy | `results/power/kr260_power_recipe.txt` |
| DSE | `dse/dse/dse_results.csv`, Table 3 |
| Quantization / accuracy | `export/quant_config.json` |
| Accelerator design | `hls/cnn_opt_v2.cpp`, `hls/README.md` |
| Repo packaging | `README.md`, `.gitignore`, directory layout |

---

## 3. Numerical consistency (pass)

All headline numbers in the abstract/results match the measurement files.

| Claim in report | Measured / computed | Status |
|-----------------|---------------------|--------|
| FPGA 0.261 ms/image | 100/100 runs, mean=min=max=0.261 | Pass |
| 12/12 golden, 0 mismatches | Repeatability log PASS | Pass |
| Cosim 25,920 cycles → 0.259 ms | `summary.json` / report | Pass |
| CPU Q16 1-core `-O2` 33.13 ms | Board CPU baseline | Pass |
| CPU Q16 1-core `-O3`+NEON 11.13 ms | `mt_results.txt` | Pass |
| CPU Q16 4-core 2.89 ms → **11×** | 2.89 / 0.261 ≈ 11.1× | Pass |
| Float 1-core 45.18 ms → 173× | 45.18 / 0.261 ≈ 173× | Pass |
| Float 4-core 5.34 ms → 20.5× | 5.34 / 0.261 ≈ 20.5× | Pass |
| Idle / FPGA / CPU power 3.16 / 3.32 / 3.41 W | INA260 means 3.1638 / 3.3215 / 3.4073 | Pass |
| FPGA energy 0.87 mJ | 3.3215 × 0.261 ≈ 0.867 mJ | Pass |
| vs float ~178× energy | 153.94 / 0.867 ≈ 177.6× | Pass |
| Float/Q16/Q8 accuracy 95.56 / 95.56 / 90.56% | `quant_config.json` | Pass |
| DSE points / DSP / cycles / errors | Match `dse_results.csv` exactly | Pass |
| `opt_v2` tiling 8×16 / 16×16 | Confirmed in `cnn_opt_v2.cpp` | Pass |
| Roofline ~650 ops/byte, 20.4 GOPS, 22% of 92 GOPS peak | Arithmetic checks out | Pass |

Stage-cycle sums for `opt_v2` (4,098 + 4,302 + 10,301 + 5,147 + 2,066 = 25,914) are consistent with the reported 25,920 cosim total.

---

## 4. Issues discovered

### 4.1 Critical / should-fix (report)

#### Issue A — Figure 3 (`fig_dse.png`) mislabeled `opt_v2`
- **Problem:** The orange “opt_v2 (chosen)” callout was associated with the wrong tiling text (`8×16 / 8×16`). That tiling is **`c3_narrow`** (332 DSPs, 0.305 ms). The real chosen design is **`8×16 / 16×16`** (460 DSPs, 0.259 ms), which matches Table 3 and the HLS code.
- **Impact:** A reader (or grader) comparing Figure 3 to Table 3 would see a contradiction.
- **Fix status:** **FIXED** in source packages. Figure regenerated with an explicit callout: `opt_v2 (chosen) 8×16 / 16×16`. Updated in:
  - `ECPS295_Final_Report_overleaf.zip`
  - `ecps295-steel-cnn-kr260-READY.zip` (`report/fig_dse.png`, `dse/dse/dse_latency_vs_dsp.png`)

#### Issue B — “Source Code and Demo” paths did not match the repo
- **Problem:** Report claimed paths/assets that are not in the submission tree:
  - `cnn_base`, `cnn_opt/opt_v2` → actual: `hls/`
  - `presentation/dse` → actual: `dse/`
  - “PyTorch training/export” → actual: `export/` goldens/weights only (no training scripts / `model.pt`)
  - “packaged bitstream” wording overstated what is in the zip
- **Impact:** Graders following the report paths would not find the files.
- **Fix status:** **FIXED** in `report.tex` (Overleaf zip + READY zip). Now points to `export/`, `hls/`, `dse/`, `board/`, and `hls/run_hls*.tcl`.

#### Issue C — PDF not yet rebuilt
- **Problem:** `ECPS295_Final_Report.pdf` is still the **18:41** pre-fix build. Fixes live in the Overleaf/source zip (**18:47**).
- **Fix status:** **NOT DONE** (no local LaTeX). **Action required:** upload the updated `ECPS295_Final_Report_overleaf.zip` to Overleaf and re-download the PDF.

---

### 4.2 Medium / package gaps (not silent bugs in the paper claims)

#### Issue D — No PyTorch training / export scripts in the repo
- Golden binaries, `weights.h`, and `quant_config.json` are present and match the reported accuracy.
- Training code / `model.pt` are **not** in the zip.
- **Fix status:** **NOT FIXED** (content was never in the package). Report wording was softened so it no longer claims training scripts are submitted. Adding scripts remains optional if you still have them elsewhere.

#### Issue E — No bitstream / Kria app package in the zip
- README already states Vivado/HLS trees and bitstreams are omitted as regenerable.
- Board bring-up docs expect a locally built `cnn_opt_v2` overlay.
- **Fix status:** **NOT FIXED** (intentional omission). Acceptable if the course allows rebuild-from-TCL; include bitstream only if required.

---

### 4.3 Low / cosmetic

#### Issue F — Repeatability log string `mism=with`
- Log lines show `mism=with` instead of `mism=0`, but every run is `PASS` with stable 0.261 ms.
- **Fix status:** **NOT FIXED** (cosmetic host-printf bug only; does not affect reported results).

#### Issue G — iCloud sync locking the live project folder
- Many files under `ecps295-steel-cnn-kr260/` were dataless/locked during review.
- **Fix status:** Worked around via zip extract. Use `ecps295-steel-cnn-kr260-READY.zip` for git upload rather than the live iCloud tree until sync completes.

---

## 5. Fix checklist

| ID | Issue | Fixed? | Where |
|----|--------|--------|--------|
| A | Figure 3 wrong `opt_v2` tiling label | **Yes** | Overleaf zip + READY zip |
| B | Source Code path mismatches | **Yes** | `report.tex` in both zips |
| C | Recompiled PDF with fixes | **No** | Recompile on Overleaf |
| D | Missing train/export Python | **No** (optional) | Add if you have it |
| E | Missing bitstream package | **No** (optional / documented) | Add only if required |
| F | `mism=with` log typo | **No** (cosmetic) | Optional host fix |
| G | iCloud lock on live tree | **Worked around** | Use READY zip |

**Bottom line:** All *report correctness* issues found (A, B) are fixed in the source packages. The submitted **PDF still needs one Overleaf rebuild (C)** to include those fixes. Package gaps D–F were noted; only C is required before final hand-in of the PDF.

---

## 6. Repo / packaging notes for git upload

Recommended tree (already in `ecps295-steel-cnn-kr260-READY.zip`):

```
hls/          baseline, opt_v1, opt_v2(+v3), TB, weights, TCL
export/       12-image golden bins + quant_config + weights headers
board/        fpga_test_cnn.c, cpu_baseline/, scripts/, SETUP.md
results/      FPGA 100-run logs, CPU, power
dse/          DSE CSV, figures, notes
report/       tex, bib, figures, PDF
README.md
.gitignore
```

Git status at review time: **not initialized**. Upload packages ready:
- `ecps295-steel-cnn-kr260-READY.zip` — project for git
- `ECPS295_Final_Report_overleaf.zip` — LaTeX with fixes

---

## 7. Recommended next steps

1. Upload updated `ECPS295_Final_Report_overleaf.zip` to Overleaf → compile → replace `ECPS295_Final_Report.pdf`.
2. Spot-check Figure 3 callout reads **`opt_v2 (chosen) 8×16 / 16×16`**.
3. Spot-check Source Code section paths (`export/`, `hls/`, `dse/`, `board/`).
4. Create the git repo from `ecps295-steel-cnn-kr260-READY.zip` (account/visibility still to confirm).
5. Optionally add training scripts / bitstream if the course rubric requires them.

---

## 8. Summary

The technical work and measured results are consistent and credible. The only material report defects found were a **wrong Figure 3 tiling label** and **outdated source-path wording**; both are corrected in the Overleaf and READY zips. Recompile the PDF, then the written report matches the package.
