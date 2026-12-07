#!/bin/bash
set -eux
echo 8 | sudo tee /proc/sys/vm/nr_hugepages
cd ~/fpga_overlay
curl -fsS -O http://192.168.1.74:8000/fpga_test_cnn
chmod +x fpga_test_cnn
sudo xmutil listapps | sed -n '1,5p'
# reload if needed
if ! sudo xmutil listapps | grep -q 'cnn_opt_v2.*0->0'; then
  sudo xmutil unloadapp || true
  sudo xmutil loadapp cnn_opt_v2
fi
sudo ./fpga_test_cnn export - 50