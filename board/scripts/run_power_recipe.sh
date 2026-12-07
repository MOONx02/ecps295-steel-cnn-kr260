#!/bin/bash
set -eu
H=$(for d in /sys/class/hwmon/hwmon*; do [ "$(cat "$d/name" 2>/dev/null)" = "ina260_u14" ] && echo "$d" && break; done)
echo "INA260=$H"

sample_ina() {
  local secs=${1:-8}
  python3 - "$H" "$secs" <<'PY'
import sys, time, statistics
base, secs = sys.argv[1], float(sys.argv[2])
vals=[]
end=time.time()+secs
while time.time()<end:
    vals.append(float(open(base+"/power1_input").read())/1e6)
    time.sleep(0.2)
print(f"ina260_W_mean={statistics.mean(vals):.4f} min={min(vals):.4f} max={max(vals):.4f} n={len(vals)}")
print(f"V_mV={open(base+'/in1_input').read().strip()} I_mA={open(base+'/curr1_input').read().strip()}")
PY
}

dump_platformstats() {
  echo "--- xlnx_platformstats ---"
  sudo xmutil xlnx_platformstats 2>&1 | tee /tmp/xlnx_ps.txt | grep -iE 'power|Power|SOM|watt|W |mW|total|rail|INA|curr|volt' || true
  # also show a compact tail
  echo "--- platformstats raw (power-ish lines + nearby) ---"
  grep -n -iE 'power|som|watt|mw|curr|volt|ina' /tmp/xlnx_ps.txt || true
}

echo "=========================================="
echo "1) IDLE POWER"
echo "=========================================="
date -Is
# stop any leftover workloads
sudo pkill -f 'fpga_test_cnn' 2>/dev/null || true
pkill -f 'test_ref' 2>/dev/null || true
sleep 2
dump_platformstats
sample_ina 10 | tee /tmp/idle_ina.txt
IDLE=$(sed -n 's/.*ina260_W_mean=\([0-9.]*\).*/\1/p' /tmp/idle_ina.txt)
echo "IDLE_W=$IDLE"

echo
echo "=========================================="
echo "2) FPGA BUSY POWER"
echo "=========================================="
cd ~/fpga_overlay
if ! sudo xmutil listapps | grep -q 'cnn_opt_v2.*0->0'; then
  sudo xmutil unloadapp || true
  sudo xmutil loadapp cnn_opt_v2
fi
echo 8 | sudo tee /proc/sys/vm/nr_hugepages >/dev/null
# warm one run
sudo ./fpga_test_cnn export - 50 >/tmp/fpga_warm.out 2>/tmp/fpga_warm.err || true
# endless loop
sudo bash -c 'cd /home/ubuntu/fpga_overlay; while true; do ./fpga_test_cnn export - 200 >/tmp/fpga_loop.out 2>/tmp/fpga_loop.err; done' &
FPID=$!
sleep 3
dump_platformstats
# sample several platformstats snapshots ~ few seconds apart as recipe asked
for i in 1 2 3 4 5; do
  echo "platformstats sample $i"
  sudo xmutil xlnx_platformstats 2>&1 | grep -iE 'power|Power|SOM|total|W |mW|INA' || true
  sleep 2
done
sample_ina 15 | tee /tmp/fpga_busy_ina.txt
FPGA=$(sed -n 's/.*ina260_W_mean=\([0-9.]*\).*/\1/p' /tmp/fpga_busy_ina.txt)
echo "FPGA_BUSY_W=$FPGA"
sudo kill $FPID 2>/dev/null || true
sudo pkill -f 'fpga_test_cnn' 2>/dev/null || true
sleep 2

echo
echo "=========================================="
echo "3) CPU BUSY POWER"
echo "=========================================="
# locate CPU binary
if [ -x "$HOME/cpu_baseline/test_ref" ]; then
  CBIN="$HOME/cpu_baseline/test_ref"
  CDATA="$HOME/cpu_baseline/artifacts/export"
elif [ -x "$HOME/cpu_baseline_ready/test_ref" ]; then
  CBIN="$HOME/cpu_baseline_ready/test_ref"
  CDATA="$HOME/cpu_baseline_ready/artifacts/export"
else
  # try find
  CBIN=$(find "$HOME" -name test_ref -type f -executable 2>/dev/null | head -1 || true)
  if [ -n "$CBIN" ]; then
    CDATA=$(dirname "$CBIN")/artifacts/export
    [ -d "$CDATA" ] || CDATA=$(dirname "$CBIN")/export
  fi
fi
echo "CPU_BIN=$CBIN DATA=$CDATA"
if [ -z "$CBIN" ] || [ ! -x "$CBIN" ]; then
  echo "CPU binary missing - will note DATA_NEEDED"
  CPU=""
else
  bash -c "while true; do '$CBIN' '$CDATA' 200 >/tmp/cpu_loop.out 2>/tmp/cpu_loop.err; done" &
  CPID=$!
  sleep 3
  dump_platformstats
  for i in 1 2 3 4 5; do
    echo "platformstats sample $i"
    sudo xmutil xlnx_platformstats 2>&1 | grep -iE 'power|Power|SOM|total|W |mW|INA' || true
    sleep 2
  done
  sample_ina 15 | tee /tmp/cpu_busy_ina.txt
  CPU=$(sed -n 's/.*ina260_W_mean=\([0-9.]*\).*/\1/p' /tmp/cpu_busy_ina.txt)
  echo "CPU_BUSY_W=$CPU"
  kill $CPID 2>/dev/null || true
  pkill -f 'test_ref' 2>/dev/null || true
fi

echo
echo "=========================================="
echo "4) ENERGY MATH"
echo "=========================================="
python3 - <<PY
idle=float("$IDLE" or "nan")
fpga=float("$FPGA" or "nan")
cpu=float("$CPU" or "nan") if "$CPU" else float("nan")
t_fpga_ms=0.261
t_cpu_ms=45.18   # float plain C headline; also compute q16
t_cpu_q16=33.13
print(f"idle_W={idle:.4f}")
print(f"fpga_busy_W={fpga:.4f}  extra_W={fpga-idle:.4f}")
e_fpga = fpga * t_fpga_ms          # mJ  (W*ms = mJ)
e_fpga_extra = (fpga-idle)*t_fpga_ms
print(f"FPGA energy_total={e_fpga:.4f} mJ/image  (busy_W * {t_fpga_ms} ms)")
print(f"FPGA energy_extra={e_fpga_extra:.4f} mJ/image  ((busy-idle)*time)")
if cpu==cpu:
  print(f"cpu_busy_W={cpu:.4f}  extra_W={cpu-idle:.4f}")
  e_cpu = cpu * t_cpu_ms
  e_cpu_q = cpu * t_cpu_q16
  print(f"CPU energy_float={e_cpu:.2f} mJ/image  (busy_W * {t_cpu_ms} ms)")
  print(f"CPU energy_q16={e_cpu_q:.2f} mJ/image  (busy_W * {t_cpu_q16} ms)")
  print(f"energy_ratio_vs_float={e_cpu/e_fpga:.1f}x")
  print(f"energy_ratio_vs_q16={e_cpu_q/e_fpga:.1f}x")
else:
  print("CPU power not measured")
# also write JSON-ish summary
open("/tmp/power_summary.txt","w").write(
f"""idle_W={idle}
fpga_busy_W={fpga}
fpga_extra_W={fpga-idle}
fpga_mJ={e_fpga}
fpga_extra_mJ={e_fpga_extra}
cpu_busy_W={cpu}
""")
print("SUMMARY_FILE=/tmp/power_summary.txt")
PY