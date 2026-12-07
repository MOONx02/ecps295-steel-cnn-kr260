/* Plain C99 inference. No SIMD, BLAS, ARM intrinsics, or dynamic allocation. */
#include "cnn_ref.h"
#include "weights.h"
#include <math.h>
#include <stddef.h>

static size_t offset(int c, int y, int x, int size)
{
    return ((size_t)c * (size_t)size + (size_t)y) * (size_t)size + (size_t)x;
}

static void conv_float(const float *input, float *output, const float *weights,
                       const float *bias, int in_channels, int out_channels, int size)
{
    int oc, y, x, ic, ky, kx;
    for (oc = 0; oc < out_channels; ++oc) {
        for (y = 0; y < size; ++y) {
            for (x = 0; x < size; ++x) {
                float sum = bias[oc];
                for (ic = 0; ic < in_channels; ++ic) {
                    for (ky = 0; ky < 3; ++ky) {
                        for (kx = 0; kx < 3; ++kx) {
                            int iy = y + ky - 1;
                            int ix = x + kx - 1;
                            /* Outside the image is zero padding: skip that term. */
                            if (iy >= 0 && iy < size && ix >= 0 && ix < size) {
                                size_t wi = (((size_t)oc * (size_t)in_channels + (size_t)ic) * 3 + (size_t)ky) * 3 + (size_t)kx;
                                sum += input[offset(ic, iy, ix, size)] * weights[wi];
                            }
                        }
                    }
                }
                output[offset(oc, y, x, size)] = sum > 0.0f ? sum : 0.0f;
            }
        }
    }
}

static void pool_float(const float *input, float *output, int channels, int size)
{
    int c, y, x, dy, dx;
    for (c = 0; c < channels; ++c) {
        for (y = 0; y < size / 2; ++y) {
            for (x = 0; x < size / 2; ++x) {
                float best = input[offset(c, 2*y, 2*x, size)];
                for (dy = 0; dy < 2; ++dy) {
                    for (dx = 0; dx < 2; ++dx) {
                        float value = input[offset(c, 2*y+dy, 2*x+dx, size)];
                        if (value > best) best = value;
                    }
                }
                output[offset(c, y, x, size/2)] = best;
            }
        }
    }
}

void cnn_forward_float(const float input[64*64], CnnFloatTrace *out)
{
    int oc, i;
    conv_float(input, out->conv1_relu, &conv1_w_f[0][0][0][0], conv1_b_f, 1, 8, 64);
    pool_float(out->conv1_relu, out->pool1, 8, 64);
    conv_float(out->pool1, out->conv2_relu, &conv2_w_f[0][0][0][0], conv2_b_f, 8, 16, 32);
    pool_float(out->conv2_relu, out->pool2, 16, 32);
    conv_float(out->pool2, out->conv3_relu, &conv3_w_f[0][0][0][0], conv3_b_f, 16, 32, 16);
    pool_float(out->conv3_relu, out->pool3, 32, 16);
    for (oc = 0; oc < 6; ++oc) {
        float sum = fc_b_f[oc];
        for (i = 0; i < 2048; ++i) sum += out->pool3[i] * fc_w_f[oc][i];
        out->logits[oc] = sum;
    }
}

/* A full dot product uses int64. Round only when storing the layer result.
   For negative integers, C division truncates toward zero, so explicitly form
   floor(acc / divisor), then round half upward. No signed negative shifts. */
int16_t cnn_requantize_q16(int64_t accumulator, int accumulator_f, int output_f)
{
    int shift = accumulator_f - output_f;
    int64_t result;
    if (shift > 0) {
        int64_t divisor = INT64_C(1) << shift;
        int64_t quotient = accumulator / divisor;
        int64_t remainder = accumulator % divisor;
        if (remainder < 0) { --quotient; remainder += divisor; }
        result = quotient + (remainder >= divisor/2 ? 1 : 0);
    } else if (shift < 0) {
        int64_t scale;
        if (-shift >= 16) {
            return accumulator > 0 ? INT16_MAX : (accumulator < 0 ? INT16_MIN : 0);
        }
        scale = INT64_C(1) << (-shift);
        if (accumulator > INT16_MAX/scale) return INT16_MAX;
        if (accumulator < INT16_MIN/scale) return INT16_MIN;
        result = accumulator * scale;
    } else {
        result = accumulator;
    }
    if (result > INT16_MAX) result = INT16_MAX;
    if (result < INT16_MIN) result = INT16_MIN;
    return (int16_t)result;
}

static void conv_q16(const int16_t *input, int16_t *output, const int16_t *weights,
                     const int64_t *bias, int in_channels, int out_channels,
                     int size, int accumulator_f, int output_f)
{
    int oc, y, x, ic, ky, kx;
    for (oc = 0; oc < out_channels; ++oc) {
        for (y = 0; y < size; ++y) {
            for (x = 0; x < size; ++x) {
                int64_t sum = bias[oc];
                for (ic = 0; ic < in_channels; ++ic) {
                    for (ky = 0; ky < 3; ++ky) {
                        for (kx = 0; kx < 3; ++kx) {
                            int iy = y + ky - 1;
                            int ix = x + kx - 1;
                            if (iy >= 0 && iy < size && ix >= 0 && ix < size) {
                                size_t wi = (((size_t)oc * (size_t)in_channels + (size_t)ic) * 3 + (size_t)ky) * 3 + (size_t)kx;
                                sum += (int64_t)input[offset(ic, iy, ix, size)] * weights[wi];
                            }
                        }
                    }
                }
                if (sum < 0) sum = 0; /* ReLU before narrowing. */
                output[offset(oc, y, x, size)] = cnn_requantize_q16(sum, accumulator_f, output_f);
            }
        }
    }
}

static void pool_q16(const int16_t *input, int16_t *output, int channels, int size)
{
    int c, y, x, dy, dx;
    for (c = 0; c < channels; ++c) {
        for (y = 0; y < size/2; ++y) {
            for (x = 0; x < size/2; ++x) {
                int16_t best = input[offset(c, 2*y, 2*x, size)];
                for (dy = 0; dy < 2; ++dy) {
                    for (dx = 0; dx < 2; ++dx) {
                        int16_t value = input[offset(c, 2*y+dy, 2*x+dx, size)];
                        if (value > best) best = value;
                    }
                }
                output[offset(c, y, x, size/2)] = best;
            }
        }
    }
}

void cnn_forward_q16(const float input[64*64], CnnFixedTrace *out)
{
    int16_t qinput[64*64];
    int i, oc;
    for (i = 0; i < 64*64; ++i) {
        double code = floor(ldexp((double)input[i], INPUT_Q16_F) + 0.5);
        if (code > INT16_MAX) code = INT16_MAX;
        if (code < INT16_MIN) code = INT16_MIN;
        qinput[i] = (int16_t)code;
    }
    conv_q16(qinput, out->conv1_relu, &conv1_w_q16[0][0][0][0], conv1_b_q16,
             1, 8, 64, CONV1_Q16_BIAS_F, CONV1_Q16_OUT_F);
    pool_q16(out->conv1_relu, out->pool1, 8, 64);
    conv_q16(out->pool1, out->conv2_relu, &conv2_w_q16[0][0][0][0], conv2_b_q16,
             8, 16, 32, CONV2_Q16_BIAS_F, CONV2_Q16_OUT_F);
    pool_q16(out->conv2_relu, out->pool2, 16, 32);
    conv_q16(out->pool2, out->conv3_relu, &conv3_w_q16[0][0][0][0], conv3_b_q16,
             16, 32, 16, CONV3_Q16_BIAS_F, CONV3_Q16_OUT_F);
    pool_q16(out->conv3_relu, out->pool3, 32, 16);
    for (oc = 0; oc < 6; ++oc) {
        int64_t sum = fc_b_q16[oc];
        for (i = 0; i < 2048; ++i) sum += (int64_t)out->pool3[i] * fc_w_q16[oc][i];
        out->logits[oc] = cnn_requantize_q16(sum, FC_Q16_BIAS_F, FC_Q16_OUT_F);
    }
}
