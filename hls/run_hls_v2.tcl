# Vitis HLS: opt_v2 only -- C sim, C synthesis, C/RTL co-sim, Vivado implementation.
# Run: vitis-run --mode hls --tcl run_hls_v2.tcl

open_project -reset cnn_opt2
set_top cnn_inference
add_files cnn.h
add_files weights.h
add_files weights.c
add_files cnn_opt_v2.cpp -cflags "-DCNN_FUSED_POOL"
add_files -tb cnn_tb.cpp -cflags "-DCNN_FUSED_POOL"
add_files -tb export
open_solution -reset "opt_v2" -flow_target vivado
set_part {xck26-sfvc784-2LV-c}
create_clock -period 10 -name default
csim_design -argv "export"
csynth_design
cosim_design -argv "export" -rtl verilog
export_design -flow impl -rtl verilog -format ip_catalog
close_project
exit
