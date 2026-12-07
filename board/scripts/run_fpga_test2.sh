#!/bin/bash
set -eux
# verify /dev/mem carveout works now
sudo python3 - <<'PY'
import os, mmap
fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
m = mmap.mmap(fd, 0x1000, offset=0x70000000)
print("ram_ok", m[0])
m.close(); os.close(fd)
PY
cd ~/fpga_overlay
# reload app after reboot
curl -fsS -O http://192.168.1.74:8000/fpga_test_cnn
chmod +x fpga_test_cnn
sudo xmutil unloadapp || true
sudo xmutil loadapp cnn_opt_v2
sudo xmutil listapps | sed -n '1,6p'
echo STATE:$(cat /sys/class/fpga_manager/fpga0/state)
sudo ./fpga_test_cnn export - 50