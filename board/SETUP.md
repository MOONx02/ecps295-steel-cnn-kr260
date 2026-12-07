# KR260 bring-up — opt_v2 on hardware

Two tracks. Do **A (CPU baseline)** as soon as the board boots. Do **B (FPGA)**
in parallel on the PC (bitstream takes ~30–60 min).

## A. Power on and ARM CPU baseline (today)

1. Insert the microSD (Ubuntu or PYNQ image for KR260).
2. Connect: USB-C power (PD), Ethernet to the same LAN as this PC, optional
   USB serial (FTDI) if you need a console.
3. Power on. Wait ~1–2 minutes for boot.
4. Find the board IP (router DHCP list, or serial login then `ip a`).
5. SSH in (defaults vary by image):
   - Ubuntu / Kria: often `ubuntu@<IP>` (password set on first boot)
   - PYNQ: often `xilinx@<IP>` / `xilinx`
6. Copy the C baseline package from this PC:

```powershell
# from Windows, with board IP set:
scp -r C:\hls\cnn\board\cpu_baseline ubuntu@BOARD_IP:~/
```

7. On the board:

```sh
uname -m                    # must be aarch64
cd ~/cpu_baseline
sudo apt update && sudo apt install -y build-essential
make clean && make
./test_ref artifacts/export 200 | tee kr260_cpu_baseline.txt
# run two more times under similar load
```

Record: float and Q16 ms/image, `gcc --version`, and that you rebuilt on the board.

## B. FPGA overlay (opt_v2)

On this PC (already have Vivado 2026.1 + exported IP):

```bat
call C:\AMDDesignTools\2026.1\Vitis\settings64.bat
cd /d C:\hls\cnn\board
vivado -mode batch -source build_overlay.tcl
```

Outputs land in `C:\hls\cnn\board\overlay\`:
- `cnn_opt_v2.bit`
- `cnn_opt_v2.hwh`

Copy to the board (PYNQ path example):

```powershell
scp C:\hls\cnn\board\overlay\cnn_opt_v2.bit C:\hls\cnn\board\overlay\cnn_opt_v2.hwh C:\hls\cnn\board\pynq_test_cnn.py ubuntu@BOARD_IP:~/cnn_overlay/
scp -r C:\hls\cnn\export ubuntu@BOARD_IP:~/cnn_overlay/export
```

On the board (needs PYNQ / `pynq` Python package):

```sh
cd ~/cnn_overlay
sudo python3 pynq_test_cnn.py
```

Expect 12/12 bit-exact vs golden logits, plus measured ms/image.

## If the SD card is blank / unknown

Flash the official **Kria KR260 Ubuntu** or **Kria-PYNQ** image to the microSD
with Balena Etcher / Raspberry Pi Imager, then start at step A.2.
PYNQ makes the FPGA test easiest; plain Ubuntu still works for the CPU baseline
and can run the FPGA test after installing PYNQ for Kria.
