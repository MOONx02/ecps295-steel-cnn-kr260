# ECPS 295: NEU steel-defect CNN, Tae's Week-1 deliverables

**Start with [DIRECTIONS.md](DIRECTIONS.md).** Measured accuracy results: [artifacts/quant_results.md](artifacts/quant_results.md).

Included: a 30-epoch trained PyTorch checkpoint, reproducible stratified split, training-only Q16/Q8 calibration and accuracy study, float/int16/int8 weights, per-layer golden fixtures, clearly commented C99 float/int16 inference and validation/timing runner, Makefile, and dataset downloader. The full original dataset and Python environment are not bundled.

| Files | Purpose |
|---|---|
| `train.py`, `common.py` | Data loader, exact proposal CNN, training and shared numerics |
| `quantize_eval.py` | Float/16/8-bit evaluation, train-only Q calibration |
| `export.py` | C arrays and little-endian golden binaries |
| `cnn_ref.c`, `cnn_ref.h`, `test_ref.c`, `Makefile` | C99 inference, layer checking, native CPU timing |
| `download_neu.py`, `requirements.txt` | Image-only public mirror downloader and dependencies |
| `test_numerics.py` | Fast unit tests for aliases, rounding, saturation, shapes |
| `artifacts/model.pt`, `split.json`, `history.json` | Supplied trained model and reproducibility records |
| `artifacts/quant_results.md`, `quant_config.json` | Accuracy/Q-format results and exact scales |
| `artifacts/export/` | Give this entire folder to Lindsay |

No repository or cloud service was created. No HLS accelerator or KR260 integration is included; those are the next teammate handoffs. The archive deliberately excludes the box-native executable: compile the C sources on your own Linux/WSL machine or board.
