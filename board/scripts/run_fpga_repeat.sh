#!/bin/bash
set -eu
echo 8 | sudo tee /proc/sys/vm/nr_hugepages >/dev/null
cd ~/fpga_overlay
# keep overlay loaded
if ! sudo xmutil listapps | grep -q 'cnn_opt_v2.*0->0'; then
  sudo xmutil unloadapp || true
  sudo xmutil loadapp cnn_opt_v2
fi
echo "=== FPGA repeatability: 5 runs x 200 inferences ==="
echo "host=$(hostname) ip=$(hostname -I | awk '{print $1}') date=$(date -Is)"
echo "overlay=$(sudo xmutil listapps | awk '/cnn_opt_v2/ {print $1,$NF}')"
echo "state=$(cat /sys/class/fpga_manager/fpga0/state)"
echo
OUT=kr260_fpga_opt_v2_repeat.txt
: > "$OUT"
for i in 1 2 3 4 5; do
  echo "----- RUN $i -----" | tee -a "$OUT"
  # drop caches lightly between runs so we're not purely warm-cache luck
  sync
  sudo ./fpga_test_cnn export - 200 2>run${i}.err | tee -a "$OUT"
  echo | tee -a "$OUT"
  sleep 1
done
echo "=== SUMMARY ===" | tee -a "$OUT"
grep -E 'timed|classified|FAIL|mismatches' "$OUT" | tee -a "$OUT"