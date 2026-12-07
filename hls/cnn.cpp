// cnn.cpp -- baseline kernels. No optimization yet: plain nested loops that
// mirror the HW1 conv2d function, plus bias / ReLU / requantization.
#include "cnn.h"

// ---------------------------------------------------------------------------
// Generic 3x3 "same" convolution, written as a template so the same body
// serves all three layers. N = input channels, M = output channels, H = W = S.
// in/out are integer codes; bias is already scaled to (F_in + F_w) bits.
// Rounding happens once per output element, after bias and ReLU.
// ---------------------------------------------------------------------------
template <int N, int M, int S>
static void conv3x3(const act_t in[N][S][S],
                    const wgt_t w[M][N][K][K],
                    const acc_t b[M],
                    int shift,                 // (F_in + F_w) - F_out
                    act_t out[M][S][S])
{
OUT_CH: for (int m = 0; m < M; m++) {
ROW:    for (int r = 0; r < S; r++) {
COL:    for (int c = 0; c < S; c++) {
            acc_t acc = b[m];
IN_CH:      for (int n = 0; n < N; n++) {
KY:         for (int ky = 0; ky < K; ky++) {
KX:         for (int kx = 0; kx < K; kx++) {
                int y = r + ky - 1;            // pad = 1
                int x = c + kx - 1;
                if (y >= 0 && y < S && x >= 0 && x < S) {   // zero padding
                    acc += (acc_t)in[n][y][x] * (acc_t)w[m][n][ky][kx];
                }
            }}}
            if (acc < 0) acc = 0;              // ReLU in accumulator domain
            out[m][r][c] = requant(acc, shift);
        }}}
}

// 2x2 max pooling, stride 2. Copies codes exactly (no change of Q format).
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

// ---- layer instances (shift = bias fractional bits - output fractional bits) ----
void conv1(const act_t in[1][64][64], act_t out[C1_OUT][64][64]) {
    conv3x3<1, C1_OUT, 64>(in, conv1_w_q16, conv1_b_q16,
                           CONV1_Q16_BIAS_F - CONV1_Q16_OUT_F, out);
}
void pool1(const act_t in[C1_OUT][64][64], act_t out[C1_OUT][32][32]) {
    maxpool2x2<C1_OUT, 64>(in, out);
}
void conv2(const act_t in[C1_OUT][32][32], act_t out[C2_OUT][32][32]) {
    conv3x3<C1_OUT, C2_OUT, 32>(in, conv2_w_q16, conv2_b_q16,
                                CONV2_Q16_BIAS_F - CONV2_Q16_OUT_F, out);
}
void pool2(const act_t in[C2_OUT][32][32], act_t out[C2_OUT][16][16]) {
    maxpool2x2<C2_OUT, 32>(in, out);
}
void conv3(const act_t in[C2_OUT][16][16], act_t out[C3_OUT][16][16]) {
    conv3x3<C2_OUT, C3_OUT, 16>(in, conv3_w_q16, conv3_b_q16,
                                CONV3_Q16_BIAS_F - CONV3_Q16_OUT_F, out);
}
void pool3(const act_t in[C3_OUT][16][16], act_t out[C3_OUT][8][8]) {
    maxpool2x2<C3_OUT, 16>(in, out);
}

// Fully connected: 2048 -> 6, no ReLU, flatten order c*64 + y*8 + x.
void fc(const act_t in[C3_OUT][8][8], act_t out[FC_OUT]) {
    const int shift = FC_Q16_BIAS_F - FC_Q16_OUT_F;
    for (int o = 0; o < FC_OUT; o++) {
        acc_t acc = fc_b_q16[o];
        for (int ch = 0; ch < C3_OUT; ch++)
            for (int y = 0; y < 8; y++)
                for (int x = 0; x < 8; x++)
                    acc += (acc_t)in[ch][y][x] * (acc_t)fc_w_q16[o][ch * 64 + y * 8 + x];
        out[o] = requant(acc, shift);
    }
}

// ---- top level: the function Vitis HLS will synthesize ----
void cnn_inference(const act_t in[1][IMG][IMG], act_t out[FC_OUT]) {
    static act_t a1[C1_OUT][64][64];
    static act_t p1[C1_OUT][32][32];
    static act_t a2[C2_OUT][32][32];
    static act_t p2[C2_OUT][16][16];
    static act_t a3[C3_OUT][16][16];
    static act_t p3[C3_OUT][8][8];
    conv1(in, a1);  pool1(a1, p1);
    conv2(p1, a2);  pool2(a2, p2);
    conv3(p2, a3);  pool3(a3, p3);
    fc(p3, out);
}
