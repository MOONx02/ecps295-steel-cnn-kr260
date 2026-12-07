#!/bin/bash
set -eux
cd ~/fpga_overlay
curl -fsS -O http://192.168.1.74:8000/fpga_test_cnn
chmod +x fpga_test_cnn
# ensure overlay still loaded
sudo xmutil listapps | sed -n '1,5p'
sudo ./fpga_test_cnn export - 50