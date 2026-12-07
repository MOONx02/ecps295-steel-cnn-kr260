// cnn_opt_v2.cpp -- optimized kernels (version 2).
//
// Same interface and bit-exact results as cnn.cpp. Structure of cnn_inference:
//
//   img (URAM) -> conv1+pool1 -> p1 (URAM) -> conv2+pool2 -> p2 (URAM)
//              -> conv3+pool3 -> p3 (URAM) -> fc
//
// - conv1 has a single input channel, so it runs as a 3x3 sliding window over
//   a 2-row line buffer: 9 taps x 8 output channels = 72 MACs per clock, one
//   pixel per clock, accumulation in registers.
// - conv2/conv3 use the Zhang FPGA'15 tiling from cnn_opt.cpp. Bias is loaded
//   on the first tap, so there is no separate init pass per tile.
// - Max pooling is done in each conv's write-out stage, so the full-size conv
//   outputs (a1/a2/a3) are never stored. ReLU and requant are monotonic, so
//   max-of-requantized here equals pool(conv) exactly.
// - conv2 and conv3 never run at the same time and share one accumulator
//   buffer. Accumulators are 64-bit, which fits the 72-bit URAM word.
// - Activation buffers pack all channels a layer reads in one clock into one
//   wide word (ARRAY_RESHAPE) instead of one memory per channel.
//
// The per-layer functions at the bottom keep the cnn.h interface (unpooled
// conv outputs) so the testbench can still check every layer.
#include "cnn.h"

// conv1: 1 -> 8 channels, 64x64. Iterates over 65x65 positions; output pixel
// (y-1, x-1) is produced at position (y, x), and the extra row/column feeds the
// bottom/right zero padding. OS = 64 writes the conv output, OS = 32 writes the
// 2x2 max-pooled output.
template <int OS>
static void conv1_window(const act_t in[1][64][64], act_t out[C1_OUT][OS][OS])
{
    const bool pool = (OS == 32);
    const int shift = CONV1_Q16_BIAS_F - CONV1_Q16_OUT_F;
#pragma HLS ARRAY_PARTITION variable=conv1_w_q16 complete dim=0
#pragma HLS ARRAY_PARTITION variable=conv1_b_q16 complete dim=1

    act_t line[2][65];             // rows y-2 and y-1
#pragma HLS ARRAY_PARTITION variable=line complete dim=1
    act_t win[3][3];
#pragma HLS ARRAY_PARTITION variable=win complete dim=0
    act_t left[C1_OUT];            // left pixel of the current 2x2 window
#pragma HLS ARRAY_PARTITION variable=left complete
    act_t top[C1_OUT][32];         // max of the top row of each 2x2 window
#pragma HLS ARRAY_PARTITION variable=top complete dim=1

LB_INIT: for (int x = 0; x < 65; x++) {
#pragma HLS PIPELINE II=1
        line[0][x] = 0;
        line[1][x] = 0;
    }
    for (int ky = 0; ky < 3; ky++)
        for (int kx = 0; kx < 3; kx++) win[ky][kx] = 0;

ROW: for (int y = 0; y < 65; y++) {
COL: for (int x = 0; x < 65; x++) {
#pragma HLS PIPELINE II=1
        act_t p = (y < 64 && x < 64) ? in[0][y][x] : (act_t)0;
        act_t col[3] = { line[0][x], line[1][x], p };
        line[0][x] = col[1];
        line[1][x] = p;
        for (int ky = 0; ky < 3; ky++) {
#pragma HLS UNROLL
            win[ky][0] = win[ky][1];
            win[ky][1] = win[ky][2];
            win[ky][2] = col[ky];
        }

        if (y > 0 && x > 0) {
            int oy = y - 1, ox = x - 1;
OUT_M:      for (int m = 0; m < C1_OUT; m++) {
#pragma HLS UNROLL
                acc_t acc = conv1_b_q16[m];
                for (int ky = 0; ky < 3; ky++)
                    for (int kx = 0; kx < 3; kx++)
                        acc += (acc_t)win[ky][kx] * (acc_t)conv1_w_q16[m][0][ky][kx];
                if (acc < 0) acc = 0;
                act_t v = requant(acc, shift);

                if (!pool) {
                    out[m][oy][ox] = v;
                } else if ((ox & 1) == 0) {
                    left[m] = v;
                } else {
                    act_t h = v > left[m] ? v : left[m];
                    if ((oy & 1) == 0) {
                        top[m][ox >> 1] = h;
                    } else {
                        act_t t = top[m][ox >> 1];
                        out[m][oy >> 1][ox >> 1] = h > t ? h : t;
                    }
                }
            }
        }
    }}
}

// Tiled 3x3 conv for conv2/conv3. acc is supplied by the caller so layers can
// share it. OS = S writes the conv output, OS = S/2 writes the 2x2 max-pooled
// output (TR and TC must be even).
template <int N, int M, int S, int TN, int TM, int TR, int TC, int OS>
static void conv3x3_tiled(const act_t in[N][S][S],
                          const wgt_t w[M][N][K][K],
                          const acc_t b[M],
                          int shift,
                          acc_t acc[TM][TR][TC],
                          act_t out[M][OS][OS])
{
#pragma HLS ARRAY_PARTITION variable=w complete dim=1
#pragma HLS ARRAY_PARTITION variable=w complete dim=2
#pragma HLS ARRAY_PARTITION variable=b complete dim=1

    act_t mx[TM];
#pragma HLS ARRAY_PARTITION variable=mx complete

TILE_M:  for (int m0 = 0; m0 < M; m0 += TM) {
TILE_R:  for (int r0 = 0; r0 < S; r0 += TR) {
TILE_C:  for (int c0 = 0; c0 < S; c0 += TC) {

TILE_N:     for (int n0 = 0; n0 < N; n0 += TN) {
KY:         for (int ky = 0; ky < K; ky++) {
KX:         for (int kx = 0; kx < K; kx++) {
ROW:        for (int r = 0; r < TR; r++) {
COL:        for (int c = 0; c < TC; c++) {
#pragma HLS PIPELINE II=1
                    int y = r0 + r + ky - 1;      // pad = 1
                    int x = c0 + c + kx - 1;
                    bool inside = (y >= 0 && y < S && x >= 0 && x < S);
                    bool first = (n0 == 0 && ky == 0 && kx == 0);

                    act_t iv[TN];
#pragma HLS ARRAY_PARTITION variable=iv complete
LOAD_N:             for (int tn = 0; tn < TN; tn++) {
#pragma HLS UNROLL
                        iv[tn] = inside ? in[n0 + tn][y][x] : (act_t)0;
                    }

MAC_M:              for (int tm = 0; tm < TM; tm++) {
#pragma HLS UNROLL
                        acc_t sum = first ? b[m0 + tm] : acc[tm][r][c];
MAC_N:                  for (int tn = 0; tn < TN; tn++) {
#pragma HLS UNROLL
                            sum += (acc_t)iv[tn] * (acc_t)w[m0 + tm][n0 + tn][ky][kx];
                        }
                        acc[tm][r][c] = sum;
                    }
                }}
            }}}

            if (OS == S) {
OUT_R:          for (int r = 0; r < TR; r++) {
OUT_C:          for (int c = 0; c < TC; c++) {
#pragma HLS PIPELINE II=1
OUT_M:              for (int tm = 0; tm < TM; tm++) {
#pragma HLS UNROLL
                        acc_t a = acc[tm][r][c];
                        if (a < 0) a = 0;
                        out[m0 + tm][r0 + r][c0 + c] = requant(a, shift);
                    }
                }}
            } else {
POOL_R:         for (int pr = 0; pr < TR / 2; pr++) {
POOL_C:         for (int pc = 0; pc < TC / 2; pc++) {
POOL_D:         for (int d = 0; d < 4; d++) {
#pragma HLS PIPELINE II=1
                    int r = 2 * pr + (d >> 1);
                    int c = 2 * pc + (d & 1);
POOL_M:             for (int tm = 0; tm < TM; tm++) {
#pragma HLS UNROLL
                        acc_t a = acc[tm][r][c];
                        if (a < 0) a = 0;
                        act_t v = requant(a, shift);
                        mx[tm] = (d == 0 || v > mx[tm]) ? v : mx[tm];
                        if (d == 3)
                            out[m0 + tm][r0 / 2 + pr][c0 / 2 + pc] = mx[tm];
                    }
                }}}
            }
}}}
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

// ---------------------------------------------------------------------------
// Design point (version 2). Multipliers per layer:
//   conv1: 3x3 window x 8 out                  ->  72 MACs, ~4,225 cycles
//   conv2: TN=8,  TM=16, tiles 16x16           -> 128 MACs, ~10,300 cycles
//   conv3: TN=16, TM=16, tiles 16x16           -> 256 MACs,  ~5,100 cycles
// conv2 and conv3 share acc[16][16][16]: one 64-bit URAM bank per output lane.
// ---------------------------------------------------------------------------
#define ACC_TM 16
#define ACC_T  16

void cnn_inference(const act_t in[1][IMG][IMG], act_t out[FC_OUT]) {
#pragma HLS INTERFACE m_axi     port=in  offset=slave bundle=gmem
#pragma HLS INTERFACE m_axi     port=out offset=slave bundle=gmem
#pragma HLS INTERFACE s_axilite port=in
#pragma HLS INTERFACE s_axilite port=out
#pragma HLS INTERFACE s_axilite port=return

    static act_t img[1][64][64];
#pragma HLS BIND_STORAGE variable=img type=ram_1p impl=uram
    for (int y = 0; y < 64; y++)
        for (int x = 0; x < 64; x++) {
#pragma HLS PIPELINE II=1
            img[0][y][x] = in[0][y][x];
        }

    // One wide word per pixel holding every channel the next layer reads at once.
    static act_t p1[C1_OUT][32][32];   // 8 x 16 b  = 128-bit words
    static act_t p2[C2_OUT][16][16];   // 16 x 16 b = 256-bit words
    static act_t p3[C3_OUT][8][8];     // conv3 writes 16 channels at a time
#pragma HLS ARRAY_RESHAPE variable=p1 complete dim=1
#pragma HLS ARRAY_RESHAPE variable=p2 complete dim=1
#pragma HLS ARRAY_RESHAPE variable=p3 cyclic factor=16 dim=1
#pragma HLS BIND_STORAGE variable=p1 type=ram_1p impl=uram
#pragma HLS BIND_STORAGE variable=p2 type=ram_1p impl=uram
// conv3 writes half a word per store (read-modify-write): needs 2 ports for II=1.
#pragma HLS BIND_STORAGE variable=p3 type=ram_2p impl=uram

    static acc_t acc[ACC_TM][ACC_T][ACC_T];
#pragma HLS ARRAY_PARTITION variable=acc complete dim=1
#pragma HLS BIND_STORAGE variable=acc type=ram_2p impl=uram

    conv1_window<32>(img, p1);
    conv3x3_tiled<C1_OUT, C2_OUT, 32, 8, ACC_TM, ACC_T, ACC_T, 16>(
        p1, conv2_w_q16, conv2_b_q16, CONV2_Q16_BIAS_F - CONV2_Q16_OUT_F, acc, p2);
    conv3x3_tiled<C2_OUT, C3_OUT, 16, 16, ACC_TM, ACC_T, ACC_T, 8>(
        p2, conv3_w_q16, conv3_b_q16, CONV3_Q16_BIAS_F - CONV3_Q16_OUT_F, acc, p3);
    fc(p3, out);
}

// ---- per-layer functions for the testbench (unpooled conv outputs) ----
template <int C, int S>
static void maxpool2x2(const act_t in[C][S][S], act_t out[C][S / 2][S / 2])
{
    for (int ch = 0; ch < C; ch++)
        for (int r = 0; r < S / 2; r++)
            for (int c = 0; c < S / 2; c++) {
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

void conv1(const act_t in[1][64][64], act_t out[C1_OUT][64][64]) {
    conv1_window<64>(in, out);
}
void pool1(const act_t in[C1_OUT][64][64], act_t out[C1_OUT][32][32]) {
    maxpool2x2<C1_OUT, 64>(in, out);
}
void conv2(const act_t in[C1_OUT][32][32], act_t out[C2_OUT][32][32]) {
    static acc_t acc[ACC_TM][ACC_T][ACC_T];
    conv3x3_tiled<C1_OUT, C2_OUT, 32, 8, ACC_TM, ACC_T, ACC_T, 32>(
        in, conv2_w_q16, conv2_b_q16, CONV2_Q16_BIAS_F - CONV2_Q16_OUT_F, acc, out);
}
void pool2(const act_t in[C2_OUT][32][32], act_t out[C2_OUT][16][16]) {
    maxpool2x2<C2_OUT, 32>(in, out);
}
void conv3(const act_t in[C2_OUT][16][16], act_t out[C3_OUT][16][16]) {
    static acc_t acc[ACC_TM][ACC_T][ACC_T];
    conv3x3_tiled<C2_OUT, C3_OUT, 16, 16, ACC_TM, ACC_T, ACC_T, 16>(
        in, conv3_w_q16, conv3_b_q16, CONV3_Q16_BIAS_F - CONV3_Q16_OUT_F, acc, out);
}
void pool3(const act_t in[C3_OUT][16][16], act_t out[C3_OUT][8][8]) {
    maxpool2x2<C3_OUT, 16>(in, out);
}

// ---- fused conv+pool, same template instances cnn_inference uses ----
void conv1_pool(const act_t in[1][64][64], act_t out[C1_OUT][32][32]) {
    conv1_window<32>(in, out);
}
void conv2_pool(const act_t in[C1_OUT][32][32], act_t out[C2_OUT][16][16]) {
    static acc_t acc[ACC_TM][ACC_T][ACC_T];
    conv3x3_tiled<C1_OUT, C2_OUT, 32, 8, ACC_TM, ACC_T, ACC_T, 16>(
        in, conv2_w_q16, conv2_b_q16, CONV2_Q16_BIAS_F - CONV2_Q16_OUT_F, acc, out);
}
void conv3_pool(const act_t in[C2_OUT][16][16], act_t out[C3_OUT][8][8]) {
    static acc_t acc[ACC_TM][ACC_T][ACC_T];
    conv3x3_tiled<C2_OUT, C3_OUT, 16, 16, ACC_TM, ACC_T, ACC_T, 8>(
        in, conv3_w_q16, conv3_b_q16, CONV3_Q16_BIAS_F - CONV3_Q16_OUT_F, acc, out);
}
