// cnn_opt.cpp -- optimized kernels (version 1).
//
// Same interface and bit-exact results as cnn.cpp, but the convolution is
// restructured in the style of Zhang et al. FPGA'15:
//
//   for each output tile (Tm channels x TR rows x TC cols):
//     acc[tm][r][c] = bias
//     for each input-channel tile (Tn channels):
//       for ky, kx:                        <- filter taps OUTSIDE
//         for r, c in tile:  PIPELINE II=1 <- one pixel per clock
//           for tm (UNROLL), tn (UNROLL):  <- Tm x Tn multipliers in parallel
//             acc[tm][r][c] += in[tn][r+ky-1][c+kx-1] * w[tm][tn][ky][kx]
//     ReLU + requantize the tile, write out
//
// Design knobs per layer: TM, TN (parallelism), TR, TC (tile size).
// Predicted compute cycles = ceil(M/TM) * ceil(N/TN) * 9 * R * C.
//
// The #pragma HLS lines are ignored by g++/clang, so this file still compiles
// and runs with the ordinary C testbench on any machine.
#include "cnn.h"

template <int N, int M, int S, int TN, int TM, int TR, int TC>
static void conv3x3_tiled(const act_t in[N][S][S],
                          const wgt_t w[M][N][K][K],
                          const acc_t b[M],
                          int shift,
                          act_t out[M][S][S])
{
    // Input: one bank per channel so TN channels can be read in the same cycle.
#pragma HLS ARRAY_PARTITION variable=in  complete dim=1
    // Weights: fully partitioned on channel dims -> one word per (tm,tn) per cycle.
#pragma HLS ARRAY_PARTITION variable=w   complete dim=1
#pragma HLS ARRAY_PARTITION variable=w   complete dim=2
#pragma HLS ARRAY_PARTITION variable=b   complete dim=1

    // Accumulator tile. One bank per output channel.
    acc_t acc[TM][TR][TC];
#pragma HLS ARRAY_PARTITION variable=acc complete dim=1

TILE_M:  for (int m0 = 0; m0 < M; m0 += TM) {
TILE_R:  for (int r0 = 0; r0 < S; r0 += TR) {
TILE_C:  for (int c0 = 0; c0 < S; c0 += TC) {

            // ---- init tile with bias ----
INIT_R:     for (int r = 0; r < TR; r++) {
INIT_C:     for (int c = 0; c < TC; c++) {
#pragma HLS PIPELINE II=1
INIT_M:         for (int tm = 0; tm < TM; tm++) {
#pragma HLS UNROLL
                    acc[tm][r][c] = b[m0 + tm];
                }
            }}

            // ---- accumulate over input-channel tiles and filter taps ----
TILE_N:     for (int n0 = 0; n0 < N; n0 += TN) {
KY:         for (int ky = 0; ky < K; ky++) {
KX:         for (int kx = 0; kx < K; kx++) {
ROW:        for (int r = 0; r < TR; r++) {
COL:        for (int c = 0; c < TC; c++) {
#pragma HLS PIPELINE II=1
                    int y = r0 + r + ky - 1;      // pad = 1
                    int x = c0 + c + kx - 1;
                    bool inside = (y >= 0 && y < S && x >= 0 && x < S);

                    // Read TN input values once, reuse them for all TM outputs.
                    act_t iv[TN];
#pragma HLS ARRAY_PARTITION variable=iv complete
LOAD_N:             for (int tn = 0; tn < TN; tn++) {
#pragma HLS UNROLL
                        iv[tn] = inside ? in[n0 + tn][y][x] : (act_t)0;
                    }

                    // TM x TN multiply-accumulates this cycle.
MAC_M:              for (int tm = 0; tm < TM; tm++) {
#pragma HLS UNROLL
                        acc_t sum = acc[tm][r][c];
MAC_N:                  for (int tn = 0; tn < TN; tn++) {
#pragma HLS UNROLL
                            sum += (acc_t)iv[tn] * (acc_t)w[m0 + tm][n0 + tn][ky][kx];
                        }
                        acc[tm][r][c] = sum;
                    }
                }}
            }}}

            // ---- ReLU + requantize + write out tile ----
OUT_R:      for (int r = 0; r < TR; r++) {
OUT_C:      for (int c = 0; c < TC; c++) {
#pragma HLS PIPELINE II=1
OUT_M:          for (int tm = 0; tm < TM; tm++) {
#pragma HLS UNROLL
                    acc_t a = acc[tm][r][c];
                    if (a < 0) a = 0;
                    out[m0 + tm][r0 + r][c0 + c] = requant(a, shift);
                }
            }}
}}}
}

// 2x2 max pool: pipelined, one output pixel per cycle per channel group.
template <int C, int S>
static void maxpool2x2(const act_t in[C][S][S], act_t out[C][S / 2][S / 2])
{
#pragma HLS ARRAY_PARTITION variable=in  complete dim=1
#pragma HLS ARRAY_PARTITION variable=out complete dim=1
    for (int r = 0; r < S / 2; r++)
        for (int c = 0; c < S / 2; c++) {
#pragma HLS PIPELINE II=1
            for (int ch = 0; ch < C; ch++) {
#pragma HLS UNROLL
                act_t a = in[ch][2 * r][2 * c];
                act_t b = in[ch][2 * r][2 * c + 1];
                act_t d = in[ch][2 * r + 1][2 * c];
                act_t e = in[ch][2 * r + 1][2 * c + 1];
                act_t mx = a;
                if (b > mx) mx = b;
                if (d > mx) mx = d;
                if (e > mx) mx = e;
                out[ch][r][c] = mx;
            }
        }
}

// ---------------------------------------------------------------------------
// Design-point choices (version 1). Multipliers per layer = TM x TN.
//   conv1: 1 in -> 8 out,  64x64 : TN=1,  TM=8   ->   8 MACs, 36,864 cycles
//   conv2: 8 in -> 16 out, 32x32 : TN=8,  TM=16  -> 128 MACs,  9,216 cycles
//   conv3: 16 in -> 32 out,16x16 : TN=16, TM=16  -> 256 MACs,  4,608 cycles
// Tile 16x16 keeps each accumulator bank small (16*16*8 B = 2 KB).
// ---------------------------------------------------------------------------
void conv1(const act_t in[1][64][64], act_t out[C1_OUT][64][64]) {
    conv3x3_tiled<1, C1_OUT, 64, 1, 8, 16, 16>(in, conv1_w_q16, conv1_b_q16,
                                               CONV1_Q16_BIAS_F - CONV1_Q16_OUT_F, out);
}
void pool1(const act_t in[C1_OUT][64][64], act_t out[C1_OUT][32][32]) {
    maxpool2x2<C1_OUT, 64>(in, out);
}
void conv2(const act_t in[C1_OUT][32][32], act_t out[C2_OUT][32][32]) {
    conv3x3_tiled<C1_OUT, C2_OUT, 32, 8, 16, 16, 16>(in, conv2_w_q16, conv2_b_q16,
                                                     CONV2_Q16_BIAS_F - CONV2_Q16_OUT_F, out);
}
void pool2(const act_t in[C2_OUT][32][32], act_t out[C2_OUT][16][16]) {
    maxpool2x2<C2_OUT, 32>(in, out);
}
void conv3(const act_t in[C2_OUT][16][16], act_t out[C3_OUT][16][16]) {
    conv3x3_tiled<C2_OUT, C3_OUT, 16, 16, 16, 16, 16>(in, conv3_w_q16, conv3_b_q16,
                                                      CONV3_Q16_BIAS_F - CONV3_Q16_OUT_F, out);
}
void pool3(const act_t in[C3_OUT][16][16], act_t out[C3_OUT][8][8]) {
    maxpool2x2<C3_OUT, 16>(in, out);
}

// FC 2048 -> 6: pipeline over the 2048 inputs, 6 MACs per cycle.
void fc(const act_t in[C3_OUT][8][8], act_t out[FC_OUT]) {
#pragma HLS ARRAY_PARTITION variable=fc_w_q16 complete dim=1
    const int shift = FC_Q16_BIAS_F - FC_Q16_OUT_F;
    acc_t acc[FC_OUT];
#pragma HLS ARRAY_PARTITION variable=acc complete
    for (int o = 0; o < FC_OUT; o++) {
#pragma HLS UNROLL
        acc[o] = fc_b_q16[o];
    }
    for (int ch = 0; ch < C3_OUT; ch++)
        for (int y = 0; y < 8; y++)
            for (int x = 0; x < 8; x++) {
#pragma HLS PIPELINE II=1
                act_t v = in[ch][y][x];
                int idx = ch * 64 + y * 8 + x;
                for (int o = 0; o < FC_OUT; o++) {
#pragma HLS UNROLL
                    acc[o] += (acc_t)v * (acc_t)fc_w_q16[o][idx];
                }
            }
    for (int o = 0; o < FC_OUT; o++) {
#pragma HLS UNROLL
        out[o] = requant(acc[o], shift);
    }
}

void cnn_inference(const act_t in[1][IMG][IMG], act_t out[FC_OUT]) {
#pragma HLS INTERFACE m_axi     port=in  offset=slave bundle=gmem
#pragma HLS INTERFACE m_axi     port=out offset=slave bundle=gmem
#pragma HLS INTERFACE s_axilite port=in
#pragma HLS INTERFACE s_axilite port=out
#pragma HLS INTERFACE s_axilite port=return

    // Copy the image on chip once; everything after runs from BRAM.
    static act_t img[1][64][64];
    for (int y = 0; y < 64; y++)
        for (int x = 0; x < 64; x++) {
#pragma HLS PIPELINE II=1
            img[0][y][x] = in[0][y][x];
        }

    static act_t a1[C1_OUT][64][64];
    static act_t p1[C1_OUT][32][32];
    static act_t a2[C2_OUT][32][32];
    static act_t p2[C2_OUT][16][16];
    static act_t a3[C3_OUT][16][16];
    static act_t p3[C3_OUT][8][8];
    // Match the partitions the layer functions expect.
#pragma HLS ARRAY_PARTITION variable=a1 complete dim=1
#pragma HLS ARRAY_PARTITION variable=p1 complete dim=1
#pragma HLS ARRAY_PARTITION variable=a2 complete dim=1
#pragma HLS ARRAY_PARTITION variable=p2 complete dim=1
#pragma HLS ARRAY_PARTITION variable=a3 complete dim=1
#pragma HLS ARRAY_PARTITION variable=p3 complete dim=1

    conv1(img, a1);  pool1(a1, p1);
    conv2(p1, a2);   pool2(a2, p2);
    conv3(p2, a3);   pool3(a3, p3);
    fc(p3, out);
}
