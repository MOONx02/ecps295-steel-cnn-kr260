# Tae: start here tomorrow

You have a complete Week-1 starter, **including a trained model**. This is separate from Vitis: train/test the network first, then give Lindsay the export. Nothing here programs the KR260 yet.

## 1. Get the images

NEU-CLS has 1,800 grayscale images: 300 each of six defects. It has **no defect-free class**.

- Browser download: https://figshare.com/articles/dataset/NEU-CLS/28903550 → **NEU-CLS.zip**, then unzip. The public API lists MD5 `19af5a1250d8ab0cb0828d31ee2b349d`. The download endpoint returned HTTP 403 on our box, even with a browser User-Agent; your browser may work.
- Working mirror used for this run: https://github.com/DL-System/NEU-CLS-Data/tree/master/NEU-CLS . We downloaded the **1,800 original 200×200 BMP images**, not the separate 9-class `NEU-CLS-64` dataset. No synthetic data was used.
- After installing dependencies below, `python download_neu.py` downloads just these image files to `data/NEU-CLS`. It does not clone a repository.

Point `--data` to the folder containing the images (or class subfolders). Supported names include full prefixes such as `crazing_1.bmp`, and original names `Cr_1.bmp`, `In_1.bmp`, `Pa_1.bmp`, `PS_1.bmp`, `RS_1.bmp`, `Sc_1.bmp`. Don't combine multiple copies of the dataset. Existing exported fixtures/model are included, but the full dataset is not bundled.

## 2. Install Python dependencies

Use regular Python 3.10+ (not the Python bundled with Vitis). From this folder:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

On Windows PowerShell use `py -m venv .venv`, then `.\.venv\Scripts\Activate.ps1` instead of the first two commands. If activation is blocked, invoke `.\.venv\Scripts\python.exe` directly; you don't need to change security settings. Training works on CPU; a GPU is not required.

## 3. Train → measure quantization → export

```sh
python download_neu.py
python test_numerics.py
python train.py --data data/NEU-CLS --epochs 30
python quantize_eval.py --data data/NEU-CLS
python export.py --data data/NEU-CLS
```

Replace `data/NEU-CLS` with your actual path if downloaded manually. On Windows quote paths with spaces. Four CPU threads and batch size 32 keep training modest. You can use `--epochs 2` for a smoke test, but report that it is not the 30-epoch experiment.

Expected: per-epoch train/test accuracy, then a markdown accuracy/Q-format table, then 12 exported held-out examples (two/class). Outputs live in `artifacts/`. `split.json` records fixed-seed stratified 80/20 indices, paths, labels, and original-file SHA256 hashes. Calibration uses **only the 1,440 training images**, with no augmentation. Both float and fixed evaluations use the same 360 held-out images. The final epoch is saved; we do not choose the best test epoch.

**Use the supplied trained model if you want to skip training.** Run the downloader, then start at `quantize_eval.py`. It checks that the dataset paths/bytes match the model's saved manifest. A mirror with renamed or re-encoded images will need a fresh training run. Keep model, quantization config, and export together; changing the model requires rerunning both later steps. Logs and `VERIFICATION.md` document the supplied run. Different Python/PyTorch versions may yield different training numbers even with the seed fixed.

## 4. Check the plain C version on Linux/WSL

```sh
make
./test_ref
# Or check a chosen export directory and time more repetitions:
./test_ref artifacts/export 100
```

On Windows run these C commands in **WSL Ubuntu** (Vitis is not required). Install `build-essential` if `gcc`/`make` is missing. If Make is unavailable, the equivalent direct command is `gcc -Iartifacts/export -O2 -std=c99 -Wall -Wextra cnn_ref.c test_ref.c artifacts/export/weights.c -o test_ref -lm`.

All seven layer outputs should say **PASS**, Q16 should have **zero code mismatches**, and predicted classes should agree with Python. Float comparisons allow `1e-4 + 1e-4*abs(golden)` because summation order differs. The timing line excludes file I/O/comparisons and includes the full inference plus trace writes; it times repeated inference on the first exported image after warmup. These are deliberately simple, single-thread C loops, not an optimized BLAS baseline. The test process exits nonzero on a mismatch or missing/malformed fixture.

The default 12-image fixtures check correctness, **not full-set accuracy**. `artifacts/quant_results.md` contains the full 360-image accuracy. To check every test image in C, run `python export.py --data data/NEU-CLS --count 360 --header-count 0`, then rerun `./test_ref`. Use `make` again if the weights changed.

## 5. Measure on the KR260 ARM CPU

Ask Xinyu for the board's Ubuntu login/address. Copy the entire project folder to your home directory on the KR260 (USB is fine; or `scp -r ecps295_cnn YOUR_USER@BOARD_IP:~/`). These are placeholders, not credentials. There is no need to install PyTorch on the board just to run the C baseline.

On the board, from the project directory:

```sh
uname -m                 # should say aarch64
# If necessary, install gcc/make with Ubuntu's build-essential package.
make clean
make
./test_ref artifacts/export 200 | tee kr260_cpu_baseline.txt
```

**Recompile on the board**—don't copy/run the box's x86 executable. Record the float and Q16 **ms/image**, repeat count, GCC version (`gcc --version`), compiler flags, CPU governor/frequency if known, and board cooling/load conditions. Run three times under similar conditions. These numbers become the ARM baseline; the box's measurements are NOT KR260 measurements. It is normal for plain int64 fixed-point C to be slower than float C. For an optional ARM cross-toolchain build: `make clean && make CC=aarch64-linux-gnu-gcc`; native compilation is simpler.

## 6. Give Lindsay the contract

Share the complete `artifacts/export/` directory—not just weights.h. It has float/Q16/Q8 weights, `quant_config.json`, per-layer binary golden data, two examples embedded in `golden.h`, and a detailed `README.md`. Compile `weights.c` exactly once. `golden.h` is optional testbench-only data.

The critical agreement is **`w[out_channel][in_channel][ky][kx]`**, feature maps **`[channel][y][x]`**, and FC **`w[6][2048]`**. Flattening after the last pool is **`c*64 + y*8 + x`**. Kernel orientation is cross-correlation, not reversed convolution. Bias, rounding, accumulator width, and the point of requantization must also match—read the export README together before HLS coding. Use explicit `AP_RND, AP_SAT`; default `ap_fixed` rounding/overflow is different. Bias and accumulation stay wide; only weights and stored activations are narrowed to 16/8 bits.

This export has no AXI interface/tiling decisions. Lindsay and Xinyu choose those. Do not reuse the old PYNQ-Z1 target: your proposal uses **KR260/K26**, and Xinyu should confirm its exact platform/part and common Vitis version for the team.

## 7. What goes in your report

Copy `quant_results.md` and the Q-format table; name the dataset source, preprocessing, seed 295, image-level stratified 1,440/360 split, final-epoch training settings, and training-only scale calibration. Report **percentage-point** loss versus float. The supplied run meets the ~1-point accuracy-loss goal for 16-bit, but **8-bit misses it**; don't hide that. Start HLS with 16-bit. Treat 8-bit/QAT/per-channel scaling as later work, not a promised result. If tuning further, create a separate validation split within training rather than tuning repeatedly on this held-out test split. Random NEU image-level test accuracy is not proof of industrial generalization or defect-free detection.

Add actual KR260 CPU timing later. Resource counts, FPGA speedup, and power remain unmeasured until the accelerator is integrated.
