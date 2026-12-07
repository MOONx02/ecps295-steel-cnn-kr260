# Vitis HLS: opt_v3 only. C sim + C synthesis by default; set HLS_FULL=1 to also
# run C/RTL co-sim and Vivado implementation (~30 min). vitis-run has no
# --tclargs, hence the environment variable:
#   vitis-run --mode hls --tcl run_hls_v3.tcl
#   set HLS_FULL=1 && vitis-run --mode hls --tcl run_hls_v3.tcl
set full [info exists ::env(HLS_FULL)]

open_project -reset cnn_opt3
set_top cnn_inference
add_files cnn.h
add_files weights.h
add_files weights.c
add_files cnn_opt_v3.cpp -cflags "-DCNN_FUSED_POOL"
add_files -tb cnn_tb.cpp -cflags "-DCNN_FUSED_POOL"
add_files -tb export
open_solution -reset "opt_v3" -flow_target vivado
set_part {xck26-sfvc784-2LV-c}
create_clock -period 10 -name default
csim_design -argv "export"
csynth_design
if {$full} {
    cosim_design -argv "export" -rtl verilog
    export_design -flow impl -rtl verilog -format ip_catalog
}
close_project
exit
