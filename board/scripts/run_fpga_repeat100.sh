#!/bin/bash
set -eu
echo 8 | sudo tee /proc/sys/vm/nr_hugepages >/dev/null
cd ~/fpga_overlay
if ! sudo xmutil listapps | grep -q 'cnn_opt_v2.*0->0'; then
  sudo xmutil unloadapp || true
  sudo xmutil loadapp cnn_opt_v2
fi
N=100
OUT=kr260_fpga_opt_v2_repeat100.txt
CSV=kr260_fpga_opt_v2_repeat100.csv
: > "$OUT"
echo "run,ms_per_image,correct,mismatches,status" > "$CSV"
echo "=== FPGA repeatability: ${N} runs x 200 inferences ===" | tee -a "$OUT"
echo "host=$(hostname) ip=$(hostname -I | awk '{print $1}') date=$(date -Is)" | tee -a "$OUT"
echo "overlay=$(sudo xmutil listapps | awk '/cnn_opt_v2/ {print $1,$NF}')" | tee -a "$OUT"
echo | tee -a "$OUT"
ok=0
fail=0
for i in $(seq 1 "$N"); do
  raw=$(sudo ./fpga_test_cnn export - 200 2>/dev/null)
  ms=$(printf '%s\n' "$raw" | awk '/timed/ {print $4; exit}')
  correct=$(printf '%s\n' "$raw" | awk '/classified/ {print $1; exit}' | cut -d/ -f1)
  mism=$(printf '%s\n' "$raw" | awk '/mismatches/ {print $(NF-2); exit}')
  # fallback parse
  if [ -z "$mism" ]; then
    mism=$(printf '%s\n' "$raw" | sed -n 's/.*, \([0-9]*\) samples with element mismatches/\1/p')
  fi
  if printf '%s\n' "$raw" | grep -q '12/12 classified correctly, 0 samples with element mismatches' \
     && [ "$ms" = "0.261" -o -n "$ms" ]; then
    status=PASS
    ok=$((ok+1))
  else
    status=FAIL
    fail=$((fail+1))
  fi
  echo "$i,$ms,$correct,$mism,$status" >> "$CSV"
  if [ $((i % 10)) -eq 0 ] || [ "$status" = "FAIL" ]; then
    echo "run $i/$N  ${ms} ms/image  ${correct}/12  mism=$mism  $status" | tee -a "$OUT"
  fi
done
echo | tee -a "$OUT"
echo "=== SUMMARY ===" | tee -a "$OUT"
echo "runs=$N pass=$ok fail=$fail" | tee -a "$OUT"
awk -F, 'NR>1 {sum+=$2; n++; if(min==""||$2<min)min=$2; if($2>max)max=$2} END {if(n) printf("ms/image: min=%.3f max=%.3f mean=%.6f n=%d\n", min,max,sum/n,n)}' "$CSV" | tee -a "$OUT"
cut -d, -f2 "$CSV" | tail -n +2 | sort | uniq -c | tee -a "$OUT"