#ifndef CNN_REF_H
#define CNN_REF_H
#include <stdint.h>
/* Each array is channel-major, then row, then column (column changes fastest). */
typedef struct {
    float conv1_relu[8*64*64], pool1[8*32*32];
    float conv2_relu[16*32*32], pool2[16*16*16];
    float conv3_relu[32*16*16], pool3[32*8*8], logits[6];
} CnnFloatTrace;
typedef struct {
    int16_t conv1_relu[8*64*64], pool1[8*32*32];
    int16_t conv2_relu[16*32*32], pool2[16*16*16];
    int16_t conv3_relu[32*16*16], pool3[32*8*8], logits[6];
} CnnFixedTrace;
void cnn_forward_float(const float input[64*64], CnnFloatTrace *out);
void cnn_forward_q16(const float input[64*64], CnnFixedTrace *out);
/* Public so tests can explicitly check AP_RND/AP_SAT boundary cases. */
int16_t cnn_requantize_q16(int64_t accumulator, int accumulator_f, int output_f);
#endif
