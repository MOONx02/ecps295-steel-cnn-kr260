# Build a KR260 Vivado overlay for the opt_v2 cnn_inference HLS IP.
# Usage (after settings64.bat):
#   vivado -mode batch -source build_overlay.tcl

set board_dir  [file normalize [file dirname [info script]]]
set proj_dir   [file join $board_dir vivado_cnn_opt_v2]
set ip_repo    [file normalize [file join $board_dir .. cnn_opt2 opt_v2 impl ip]]
set out_dir    [file join $board_dir overlay]
set part       xck26-sfvc784-2LV-c
set board_part xilinx.com:kr260_som:part0:1.1

file mkdir $out_dir
if {[file exists $proj_dir]} {
  file delete -force $proj_dir
}

puts "INFO: Installing / refreshing KR260 board files if needed..."
catch {
  xhub::refresh_catalog [xhub::get_xstores xilinx_board_store]
  foreach it [xhub::get_xitems *kr260*] {
    catch {xhub::install [list $it]}
  }
}

puts "INFO: Creating project at $proj_dir"
create_project cnn_opt_v2 $proj_dir -part $part -force
if {[catch {set_property board_part $board_part [current_project]} err]} {
  puts "WARN: board_part $board_part not available ($err); trying 1.0"
  catch {set_property board_part xilinx.com:kr260_som:part0:1.0 [current_project]}
}

set_property ip_repo_paths $ip_repo [current_project]
update_ip_catalog -rebuild

create_bd_design "design_1"

create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.5 zynq_ultra_ps_e_0
if {[catch {
  apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
    -config {apply_board_preset "1"} [get_bd_cells zynq_ultra_ps_e_0]
} err]} {
  puts "WARN: board preset failed ($err)"
}

# HPM0 = control master; HP0 = HLS data slave into DDR. Disable unused HPM1.
set_property -dict [list \
  CONFIG.PSU__USE__M_AXI_GP0 {1} \
  CONFIG.PSU__USE__M_AXI_GP1 {0} \
  CONFIG.PSU__USE__S_AXI_GP2 {1} \
  CONFIG.PSU__SAXIGP2__DATA_WIDTH {128} \
  CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100} \
] [get_bd_cells zynq_ultra_ps_e_0]

create_bd_cell -type ip -vlnv xilinx.com:hls:cnn_inference:1.0 cnn_inference_0

# Control: HPM0 -> SmartConnect -> s_axi_control
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
  -config { Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} \
            Master {/zynq_ultra_ps_e_0/M_AXI_HPM0_FPD} Slave {/cnn_inference_0/s_axi_control} \
            ddr_seg {Auto} intc_ip {New AXI SmartConnect} master_apm {0}} \
  [get_bd_intf_pins cnn_inference_0/s_axi_control]

# Data path wired by hand (automation often fails to see HP0).
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 axi_smc_gmem
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] [get_bd_cells axi_smc_gmem]

connect_bd_intf_net [get_bd_intf_pins cnn_inference_0/m_axi_gmem] \
                    [get_bd_intf_pins axi_smc_gmem/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_smc_gmem/M00_AXI] \
                    [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP0_FPD]

connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] [get_bd_pins axi_smc_gmem/aclk]
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] \
               [get_bd_pins zynq_ultra_ps_e_0/saxihp0_fpd_aclk]

# Reuse the reset produced by the control-path automation.
set rst_pin [get_bd_pins -quiet rst_ps*_peripheral_aresetn]
if {$rst_pin eq ""} {
  set rst_pin [lindex [get_bd_pins -quiet */peripheral_aresetn] 0]
}
if {$rst_pin eq ""} {
  error "Could not find peripheral_aresetn from the control-path reset block"
}
connect_bd_net $rst_pin [get_bd_pins axi_smc_gmem/aresetn]

# Address map: HLS master -> DDR through HP0
assign_bd_address
# Make sure HP0 DDR range is mapped for the HLS master space
catch {assign_bd_address [get_bd_addr_segs zynq_ultra_ps_e_0/SAXIGP2/HP0_DDR_LOW]}

regenerate_bd_layout
validate_bd_design
save_bd_design

set wrapper_file [make_wrapper -files [get_files design_1.bd] -top]
add_files -norecurse $wrapper_file
set_property top design_1_wrapper [current_fileset]
update_compile_order -fileset sources_1

puts "INFO: Launching synth + impl + bitstream..."
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1

set status [get_property STATUS [get_runs impl_1]]
puts "INFO: impl_1 status = $status"
if {![string match "*Complete*" $status]} {
  error "Implementation / bitstream failed: $status"
}

set bit [glob -nocomplain [file join $proj_dir cnn_opt_v2.runs impl_1 *.bit]]
if {[llength $bit] == 0} { error "No .bit produced" }
file copy -force [lindex $bit 0] [file join $out_dir cnn_opt_v2.bit]

set hwh [concat \
  [glob -nocomplain [file join $proj_dir cnn_opt_v2.gen sources_1 bd design_1 hw_handoff *.hwh]] \
  [glob -nocomplain [file join $proj_dir cnn_opt_v2.srcs sources_1 bd design_1 hw_handoff *.hwh]]]
if {[llength $hwh] == 0} {
  error "No .hwh produced"
}
file copy -force [lindex $hwh 0] [file join $out_dir cnn_opt_v2.hwh]

puts "INFO: Overlay ready:"
puts "  [file join $out_dir cnn_opt_v2.bit]"
puts "  [file join $out_dir cnn_opt_v2.hwh]"
exit 0
