// cnn_opt_v3.cpp -- optimized kernels (version 3).
//
// Same interface and bit-exact results as cnn.cpp. Structure of cnn_inference:
//
//   in (AXI) -> conv1+pool1 -> p1 (URAM) -> conv2+pool2 -> p2 (BRAM)
//            -> conv3+pool3 -> p3 (BRAM) -> fc
//
// Differences from cnn_opt_v2.cpp:
// - conv1 reads the input image straight from the AXI port in raster order;
//   there is no on-chip copy of the image.
// - conv2/conv3 double-buffer the accumulator: while a tile is computed into
//   one buffer, the previous tile is written out (ReLU, requant, pool) from the
//   other buffer during the first tap pass. Only the last tile's write-out is
//   a separate pass.
//
// - conv1 has a single input channel, so it runs as a 3x3 sliding window over
//   a 2-row line buffer: 9 taps x 8 output channels = 72 MACs per clock, one
//   pixel per clock, accumulation in registers.
// - conv2/conv3 use the Zhang FPGA'15 tiling from cnn_opt.cpp. Bias is loaded
//   on the first tap, so there is no separate init pass per tile.
// - Max pooling is done in each conv's write-out stage, so the full-size conv
//   outputs (a1/a2/a3) are never stored. ReLU and requant are monotonic, so
//   max-of-requantized here equals pool(conv) exactly.
// - conv2 and conv3 never run at the same time and share the two accumulator
//   buffers. Accumulators are 64-bit, which fits the 72-bit URAM word.
// - p1 packs all channels conv2 reads in one clock into one wide word
//   (ARRAY_RESHAPE). p2/p3 use one memory per channel, because the write-out
//   inside the conv loop stores 16 channels in one clock.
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

// One step of writing out a finished tile from accumulator buffer acc1 (from1)
// or acc0. Steps s = 0 .. TR*TC-1. OS = S: ReLU + requant of element s.
// OS = S/2: steps go in fours over each 2x2 window (TR, TC even) and the
// pooled value is written on the 4th; mx carries the running max.
template <int M, int S, int TM, int TR, int TC, int OS>
static void drain_step(const acc_t acc0[TM][TR][TC], const acc_t acc1[TM][TR][TC],
                       bool from1, int s, int mt, int r0, int c0, int shift,
                       act_t mx[TM], act_t out[M][OS][OS])
{
#pragma HLS INLINE
    int r, c, d = s & 3, q = s >> 2;
    if (OS == S) {
        r = s / TC;
        c = s % TC;
    } else {
        r = 2 * (q / (TC / 2)) + (d >> 1);
        c = 2 * (q % (TC / 2)) + (d & 1);
    }
DRAIN_M:
    for (int tm = 0; tm < TM; tm++) {
#pragma HLS UNROLL
        acc_t a;
        if (from1) a = acc1[tm][r][c];
        else       a = acc0[tm][r][c];
        if (a < 0) a = 0;
        act_t v = requant(a, shift);
        if (OS == S) {
            out[mt * TM + tm][r0 + r][c0 + c] = v;
        } else {
            mx[tm] = (d == 0 || v > mx[tm]) ? v : mx[tm];
            if (d == 3)
                out[mt * TM + tm][r0 / 2 + q / (TC / 2)][c0 / 2 + q % (TC / 2)] = mx[tm];
        }
    }
}

// Tiled 3x3 conv for conv2/conv3 with a double-buffered accumulator supplied
// by the caller (so layers can share it). A tile is computed into one buffer
// while the previous tile is written out from the other during the first tap
// pass (n0 = ky = kx = 0, exactly TR*TC iterations). OS = S writes the conv
// output, OS = S/2 the 2x2 max-pooled output (TR and TC must be even).
template <int N, int M, int S, int TN, int TM, int TR, int TC, int OS>
static void conv3x3_tiled(const act_t in[N][S][S],
                          const wgt_t w[M][N][K][K],
                          const acc_t b[M],
                          int shift,
                          acc_t acc0[TM][TR][TC],
                          acc_t acc1[TM][TR][TC],
                          act_t out[M][OS][OS])
{
#pragma HLS ARRAY_PARTITION variable=w complete dim=1
#pragma HLS ARRAY_PARTITION variable=w complete dim=2
#pragma HLS ARRAY_PARTITION variable=b complete dim=1
// The buffer being computed is re-read at the same (r, c) TR*TC iterations
// after it is written, far beyond the pipeline depth; the buffer being written
// out is not written during the tile.
#pragma HLS DEPENDENCE variable=acc0 inter false
#pragma HLS DEPENDENCE variable=acc1 inter false

    act_t mx[TM];
#pragma HLS ARRAY_PARTITION variable=mx complete

    // Tiles are numbered t = 0, 1, ... in loop order; tile t accumulates into
    // acc1 when t is odd. All per-tile state is derived from the loop indices
    // (no flags updated after the inner loops), because HLS flattens the tile
    // loops into the pipeline.
    const int NR = S / TR, NC = S / TC, NTILES = (M / TM) * NR * NC;

TILE_M:  for (int m0 = 0; m0 < M; m0 += TM) {
TILE_R:  for (int r0 = 0; r0 < S; r0 += TR) {
TILE_C:  for (int c0 = 0; c0 < S; c0 += TC) {
            const int t = ((m0 / TM) * NR + r0 / TR) * NC + c0 / TC;
            const bool cur1 = t & 1;
            const bool pending = t > 0;
            const int tp = t - 1;        // tile to write out
            const int pmt = tp / (NR * NC);
            const int pr0 = ((tp / NC) % NR) * TR;
            const int pc0 = (tp % NC) * TC;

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

                    if (first && pending)
                        drain_step<M, S, TM, TR, TC, OS>(acc0, acc1, !cur1, r * TC + c,
                                                         pmt, pr0, pc0, shift, mx, out);

                    act_t iv[TN];
#pragma HLS ARRAY_PARTITION variable=iv complete
LOAD_N:             for (int tn = 0; tn < TN; tn++) {
#pragma HLS UNROLL
                        iv[tn] = inside ? in[n0 + tn][y][x] : (act_t)0;
                    }

MAC_M:              for (int tm = 0; tm < TM; tm++) {
#pragma HLS UNROLL
                        acc_t sum;
                        if (first)     sum = b[m0 + tm];
                        else if (cur1) sum = acc1[tm][r][c];
                        else           sum = acc0[tm][r][c];
MAC_N:                  for (int tn = 0; tn < TN; tn++) {
#pragma HLS UNROLL
                            sum += (acc_t)iv[tn] * (acc_t)w[m0 + tm][n0 + tn][ky][kx];
                        }
                        if (cur1) acc1[tm][r][c] = sum;
                        else      acc0[tm][r][c] = sum;
                    }
                }}
            }}}
}}}

DRAIN:
    for (int s = 0; s < TR * TC; s++) {
#pragma HLS PIPELINE II=1
        drain_step<M, S, TM, TR, TC, OS>(acc0, acc1, (NTILES - 1) & 1, s,
                                         M / TM - 1, S - TR, S - TC, shift, mx, out);
    }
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
// Design point (version 3). Multipliers per layer:
//   conv1: 3x3 window x 8 out                  ->  72 MACs, ~4,300 cycles
//   conv2: TN=8,  TM=16, tiles 16x16           -> 128 MACs, ~9,500 cycles
//   conv3: TN=16, TM=16, tiles 16x16           -> 256 MACs, ~4,900 cycles
// conv2 and conv3 share two accumulator buffers acc0/acc1[16][16][16]: one
// 64-bit URAM bank per output lane per buffer.
// ---------------------------------------------------------------------------
#define ACC_TM 16
#define ACC_T  16

void cnn_inference(const act_t in[1][IMG][IMG], act_t out[FC_OUT]) {
#pragma HLS INTERFACE m_axi     port=in  offset=slave bundle=gmem
#pragma HLS INTERFACE m_axi     port=out offset=slave bundle=gmem
#pragma HLS INTERFACE s_axilite port=in
#pragma HLS INTERFACE s_axilite port=out
#pragma HLS INTERFACE s_axilite port=return

    // One wide word per pixel holding every channel the next layer reads at once.
    // p2/p3 are written one channel per store from inside the conv loop, so
    // they get one bank per channel written in a clock instead of wide words.
    static act_t p1[C1_OUT][32][32];   // 8 x 16 b  = 128-bit words
    static act_t p2[C2_OUT][16][16];   // 16 banks
    static act_t p3[C3_OUT][8][8];     // 16 banks, conv3 writes 16 channels at a time
#pragma HLS ARRAY_RESHAPE variable=p1 complete dim=1
#pragma HLS ARRAY_PARTITION variable=p2 complete dim=1
#pragma HLS ARRAY_PARTITION variable=p3 cyclic factor=16 dim=1
#pragma HLS BIND_STORAGE variable=p1 type=ram_1p impl=uram
#pragma HLS BIND_STORAGE variable=p2 type=ram_1p impl=bram
#pragma HLS BIND_STORAGE variable=p3 type=ram_1p impl=bram

    static acc_t acc0[ACC_TM][ACC_T][ACC_T];
    static acc_t acc1[ACC_TM][ACC_T][ACC_T];
#pragma HLS ARRAY_PARTITION variable=acc0 complete dim=1
#pragma HLS ARRAY_PARTITION variable=acc1 complete dim=1
#pragma HLS BIND_STORAGE variable=acc0 type=ram_2p impl=uram
#pragma HLS BIND_STORAGE variable=acc1 type=ram_2p impl=uram

    conv1_window<32>(in, p1);
    conv3x3_tiled<C1_OUT, C2_OUT, 32, 8, ACC_TM, ACC_T, ACC_T, 16>(
        p1, conv2_w_q16, conv2_b_q16, CONV2_Q16_BIAS_F - CONV2_Q16_OUT_F, acc0, acc1, p2);
    conv3x3_tiled<C2_OUT, C3_OUT, 16, 16, ACC_TM, ACC_T, ACC_T, 8>(
        p2, conv3_w_q16, conv3_b_q16, CONV3_Q16_BIAS_F - CONV3_Q16_OUT_F, acc0, acc1, p3);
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
    static acc_t acc0[ACC_TM][ACC_T][ACC_T], acc1[ACC_TM][ACC_T][ACC_T];
    conv3x3_tiled<C1_OUT, C2_OUT, 32, 8, ACC_TM, ACC_T, ACC_T, 32>(
        in, conv2_w_q16, conv2_b_q16, CONV2_Q16_BIAS_F - CONV2_Q16_OUT_F, acc0, acc1, out);
}
void pool2(const act_t in[C2_OUT][32][32], act_t out[C2_OUT][16][16]) {
    maxpool2x2<C2_OUT, 32>(in, out);
}
void conv3(const act_t in[C2_OUT][16][16], act_t out[C3_OUT][16][16]) {
    static acc_t acc0[ACC_TM][ACC_T][ACC_T], acc1[ACC_TM][ACC_T][ACC_T];
    conv3x3_tiled<C2_OUT, C3_OUT, 16, 16, ACC_TM, ACC_T, ACC_T, 16>(
        in, conv3_w_q16, conv3_b_q16, CONV3_Q16_BIAS_F - CONV3_Q16_OUT_F, acc0, acc1, out);
}
void pool3(const act_t in[C3_OUT][16][16], act_t out[C3_OUT][8][8]) {
    maxpool2x2<C3_OUT, 16>(in, out);
}

// ---- fused conv+pool, same template instances cnn_inference uses ----
void conv1_pool(const act_t in[1][64][64], act_t out[C1_OUT][32][32]) {
    conv1_window<32>(in, out);
}
void conv2_pool(const act_t in[C1_OUT][32][32], act_t out[C2_OUT][16][16]) {
    static acc_t acc0[ACC_TM][ACC_T][ACC_T], acc1[ACC_TM][ACC_T][ACC_T];
    conv3x3_tiled<C1_OUT, C2_OUT, 32, 8, ACC_TM, ACC_T, ACC_T, 16>(
        in, conv2_w_q16, conv2_b_q16, CONV2_Q16_BIAS_F - CONV2_Q16_OUT_F, acc0, acc1, out);
}
void conv3_pool(const act_t in[C2_OUT][16][16], act_t out[C3_OUT][8][8]) {
    static acc_t acc0[ACC_TM][ACC_T][ACC_T], acc1[ACC_TM][ACC_T][ACC_T];
    conv3x3_tiled<C2_OUT, C3_OUT, 16, 16, ACC_TM, ACC_T, ACC_T, 8>(
        in, conv3_w_q16, conv3_b_q16, CONV3_Q16_BIAS_F - CONV3_Q16_OUT_F, acc0, acc1, out);
}
