#!/bin/bash
set -eux
echo CMDLINE:$(cat /proc/cmdline)
# Skip python; run C tester carveout path directly
cd ~/fpga_overlay
curl -fsS -O http://192.168.1.74:8000/fpga_test_cnn
chmod +x fpga_test_cnn
# Ensure firmware app still present
ls -la /lib/firmware/xilinx/cnn_opt_v2/ || {
  sudo mkdir -p /lib/firmware/xilinx/cnn_opt_v2
  sudo cp -f cnn_opt_v2.bit.bin cnn_opt_v2.dtbo shell.json /lib/firmware/xilinx/cnn_opt_v2/
}
sudo xmutil unloadapp || true
sleep 1
sudo xmutil loadapp cnn_opt_v2
sudo xmutil listapps
echo STATE:$(cat /sys/class/fpga_manager/fpga0/state)
sudo ./fpga_test_cnn export - 50; echo EXIT:$?