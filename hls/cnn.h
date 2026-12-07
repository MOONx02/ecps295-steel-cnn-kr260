// cnn.h -- 16-bit fixed-point CNN for NEU defect classification (ECPS 295 project)
// Baseline (unoptimized) version. All sizes are compile-time constants so Vitis HLS
// can synthesize it directly. Matches Tae's export contract (README.md).
#ifndef CNN_H
#define CNN_H

#include <stdint.h>
#include "weights.h"

// ---- network dimensions ----
#define IMG      64          // input is 1 x 64 x 64
#define K        3           // 3x3 filters, stride 1, zero pad 1
#define C1_OUT   8           // conv1: 1  -> 8  channels @ 64x64, pool -> 32x32
#define C2_OUT   16          // conv2: 8  -> 16 channels @ 32x32, pool -> 16x16
#define C3_OUT   32          // conv3: 16 -> 32 channels @ 16x16, pool -> 8x8
#define FC_IN    2048        // 32 * 8 * 8
#define FC_OUT   6

// ---- fixed-point types ----
// Activations and weights are 16-bit signed integer codes (value = code * 2^-F).
// The accumulator is a plain int64: the export contract requires an exact
// full-precision integer dot product with ONE rounding at the end.
typedef int16_t act_t;
typedef int16_t wgt_t;
typedef int64_t acc_t;

// ---- top-level inference ----
// in : input image codes, Q(16,2,14), layout [1][64][64]
// out: 6 logits, Q(16,7,9)
void cnn_inference(const act_t in[1][IMG][IMG], act_t out[FC_OUT]);

// ---- per-layer functions (exposed so the testbench can check layer by layer) ----
void conv1(const act_t in[1][64][64],  act_t out[C1_OUT][64][64]);
void pool1(const act_t in[C1_OUT][64][64], act_t out[C1_OUT][32][32]);
void conv2(const act_t in[C1_OUT][32][32], act_t out[C2_OUT][32][32]);
void pool2(const act_t in[C2_OUT][32][32], act_t out[C2_OUT][16][16]);
void conv3(const act_t in[C2_OUT][16][16], act_t out[C3_OUT][16][16]);
void pool3(const act_t in[C3_OUT][16][16], act_t out[C3_OUT][8][8]);
void fc(const act_t in[C3_OUT][8][8], act_t out[FC_OUT]);

#ifdef CNN_FUSED_POOL
// conv + ReLU + 2x2 max pool in one pass, as cnn_inference runs them.
// Only implementations that fuse pooling (cnn_opt_v2.cpp) define these.
void conv1_pool(const act_t in[1][64][64],      act_t out[C1_OUT][32][32]);
void conv2_pool(const act_t in[C1_OUT][32][32], act_t out[C2_OUT][16][16]);
void conv3_pool(const act_t in[C2_OUT][16][16], act_t out[C3_OUT][8][8]);
#endif

// Requantize an accumulator to a 16-bit code: arithmetic right shift by `shift`
// bits with round-to-nearest (ties toward +inf), then saturate. This is exactly
// AP_RND + AP_SAT from the export contract.
static inline act_t requant(acc_t acc, int shift) {
    acc_t half = (acc_t)1 << (shift - 1);
    acc_t r = (acc + half) >> shift;           // floor((acc + 0.5ulp) / 2^shift)
    if (r >  32767) r =  32767;
    if (r < -32768) r = -32768;
    return (act_t)r;
}

#endif
