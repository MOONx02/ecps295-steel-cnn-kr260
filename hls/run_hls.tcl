# Needs cnn.h, cnn.cpp, cnn_opt.cpp, cnn_tb.cpp, weights.h, weights.c and the
# export/ folder (sample_*.bin) in this directory.

# ---- project 1: baseline (no pragmas) ----
open_project -reset cnn_base
set_top cnn_inference
add_files cnn.h
add_files weights.h
add_files weights.c
add_files cnn.cpp
add_files -tb cnn_tb.cpp
add_files -tb export
open_solution -reset "baseline" -flow_target vivado
set_part {xck26-sfvc784-2LV-c}
create_clock -period 10 -name default
csim_design -argv "export"
csynth_design
close_project

# ---- project 2: optimized (tiled, pipelined, unrolled) ----
open_project -reset cnn_opt
set_top cnn_inference
add_files cnn.h
add_files weights.h
add_files weights.c
add_files cnn_opt.cpp
add_files -tb cnn_tb.cpp
add_files -tb export
open_solution -reset "opt_v1" -flow_target vivado
set_part {xck26-sfvc784-2LV-c}
create_clock -period 10 -name default
csim_design -argv "export"
csynth_design
close_project
exit