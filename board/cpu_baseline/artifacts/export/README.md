# Export contract (send this entire directory to Lindsay)

- Class indices 0..5: crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches.
- Input: grayscale bilinear-resized 64x64, pixel/255, shape [1][64][64]. No mean subtraction.
- Conv cross-correlation (do not reverse kernel): w[out][in][ky][kx], 3x3, stride 1, zero pad 1; bias[out].
- Float weights `_f`; signed integer codes `_q16`/`_q8`. FC w[6][2048], bias[6].
- Features [channel][y][x], x fastest; flatten after pool3 is c*64+y*8+x.
- Each conv -> bias -> ReLU -> activation quantization -> maxpool2x2 stride2. Pool does not change Q format. FC -> bias -> quantization; NO softmax/ReLU after FC. Argmax of logits gives class.
- Binaries have NO header: little-endian IEEE float32 (`_f32`), signed int16 (`_q16`), signed int8 (`_q8`). Read counts from manifest.json. Q binaries contain integer CODES; real value = code * 2^-F. Stage outputs are after ReLU, after pool, and final logits.
- weights.h declares arrays; compile weights.c exactly ONCE for definitions. golden.h embeds the first fixtures for an HLS C testbench; don't include it in production.
- Q(W,I) means signed total W bits, I INCLUDES sign, F=W-I. `*_W_F/I`, `*_OUT_F/I`, `INPUT_Q*_F/I`, and `*_BIAS_F` macros specify scales. Width is in the Q16/Q8 name.
- Round-nearest AP_RND: floor(real*2^F + 0.5), half ties toward positive infinity (NOT ties-to-even). Saturate signed to [-2^(W-1), 2^(W-1)-1] (AP_SAT). These are NOT the defaults of ap_fixed: specify AP_RND, AP_SAT explicitly.
- Weights are quantized once. Bias is an int64 code with fractional bits F_input+F_weight, rounded but not narrowed to W bits. Full dot product sums integer products plus bias in signed int64, with NO per-MAC rounding/saturation. ReLU in accumulator domain. Requantize ONCE to output F with AP_RND and AP_SAT. Use a sufficiently wide ap_fixed accumulator (at least 64 total bits with F_input+F_weight fractional bits) or ap_int<64>; don't assign every partial sum back to a narrow activation type.
- Pooling copies integer codes exactly. Input is quantized before conv1. Zero padding is integer zero.
- Calibration uses only unaugmented TRAINING images. quant_config.json binds this export to model.pt by SHA256. Do not mix exports from different runs. No test-set scale fitting.
- Simulation uses CPU float64 operations on integer codes with a conservative <2^53 MAC bound; these sums are exact integers. C uses int64 MACs and bit-exact integer rounding. This is a full-precision-accumulator fixed-point model, not per-operation narrow ap_fixed arithmetic.
