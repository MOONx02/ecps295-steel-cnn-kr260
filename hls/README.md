# HLS baseline CNN (16-bit fixed point)

Files
- cnn.h / cnn.cpp   BASELINE kernels (no pragmas): conv1-3, pool1-3, fc, top cnn_inference
- cnn_opt.cpp       OPTIMIZED kernels, same interface: Zhang FPGA'15 tiled conv with
                    PIPELINE II=1, UNROLL Tm x Tn, ARRAY_PARTITION; bit-exact with baseline
- cnn_tb.cpp        C testbench, compares every layer bit-for-bit with Tae's golden .bin files
- weights.h/.c      Tae's export (copied unchanged, CRLF stripped)
- run_hls.tcl       Vitis HLS script: C sim + C synthesis for the KR260 (xck26), 100 MHz

Quick check on any PC with g++ (no Vitis needed):
    g++ -O2 -o cnn_tb     cnn_tb.cpp cnn.cpp     weights.c && ./cnn_tb     export
    g++ -O2 -o cnn_tb_opt cnn_tb.cpp cnn_opt.cpp weights.c && ./cnn_tb_opt export
    (export = dir containing sample_000_input_f32.bin etc.; on macOS use the same commands)

Vitis HLS:
    copy the export/ folder (the .bin files) next to these sources, then
    vitis_hls -f run_hls.tcl
Reports:
    cnn_hls/baseline/syn/report/cnn_inference_csynth.rpt
    cnn_hls/opt_v1/syn/report/cnn_inference_csynth.rpt
Please send both (latency in cycles + the Utilization Estimates table).

Status: both versions pass all 12 samples with 0 mismatches.
opt_v1 design point (TN x TM): conv1 1x8, conv2 8x16, conv3 16x16, tiles 16x16.
Predicted compute cycles: conv1 36,864 / conv2 9,216 / conv3 4,608 (formula
ceil(M/TM)*ceil(N/TN)*9*R*C); about 400 DSPs expected.

## opt_v2

- cnn_opt_v2.cpp    conv1 as a 3x3 sliding window, pooling merged into each conv,
                    one accumulator shared by conv2/conv3, buffers in URAM.
                    Bit-exact with baseline.
- run_hls_v2.tcl    opt_v2 only: C sim, C synthesis, C/RTL co-sim, Vivado
                    implementation (~30 min). Builds with -DCNN_FUSED_POOL, which
                    makes cnn_tb.cpp also check the merged conv+pool stages.

Vitis 2026.1 has no vitis_hls command. From a Command Prompt:
    call C:\AMDDesignTools\2026.1\Vitis\settings64.bat
    vitis-run --mode hls --tcl run_hls.tcl        (baseline + opt_v1)
    vitis-run --mode hls --tcl run_hls_v2.tcl     (opt_v2)
Reports land in cnn_base\baseline, cnn_opt\opt_v1 and cnn_opt2\opt_v2.

opt_v2 results: 25,920 cycles (0.26 ms @ 100 MHz, measured in co-sim), timing met
after place and route (9.127 ns), LUT 18%, DSP 37%, BRAM 9%, URAM 42%.

Also in this package:
- reports\         key synthesis, co-sim and implementation reports for all designs
- ip\              opt_v2 exported as a Vivado IP (for the board block design)
- presentation\    progress_log.md (numbers + sources) and slides.md
