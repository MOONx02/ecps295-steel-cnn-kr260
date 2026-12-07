// cnn_tb.cpp -- C testbench. Reads Tae's per-layer golden binaries for all 12
// samples, quantizes the float input to Q(16,2,14), runs the layers one by one
// and compares every element bit-for-bit against the _q16 golden codes.
// Usage: ./cnn_tb <path to export dir with sample_*.bin>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include "cnn.h"

static const int NUM_SAMPLES = 12;

static bool load(const char* dir, int id, const char* stage, const char* fmt,
                 void* buf, size_t bytes) {
    char path[512];
    snprintf(path, sizeof path, "%s/sample_%03d_%s_%s.bin", dir, id, stage, fmt);
    FILE* f = fopen(path, "rb");
    if (!f) { printf("  cannot open %s\n", path); return false; }
    size_t n = fread(buf, 1, bytes, f);
    fclose(f);
    if (n != bytes) { printf("  short read %s (%zu/%zu)\n", path, n, bytes); return false; }
    return true;
}

// Compare and print the first few mismatches. Returns number of mismatches.
static int compare(const char* name, const act_t* got, const act_t* ref, int n) {
    int bad = 0, maxdiff = 0;
    for (int i = 0; i < n; i++) {
        int d = abs((int)got[i] - (int)ref[i]);
        if (d) {
            if (bad < 3) printf("    %s[%d]: got %d, expected %d\n", name, i, got[i], ref[i]);
            bad++;
            if (d > maxdiff) maxdiff = d;
        }
    }
    printf("  %-11s %s (%d/%d mismatches, max |diff| = %d)\n",
           name, bad ? "FAIL" : "ok  ", bad, n, maxdiff);
    return bad;
}

int main(int argc, char** argv) {
    const char* dir = argc > 1 ? argv[1] : ".";

    static float  in_f[1][64][64];
    static act_t  in_q[1][64][64];
    static act_t  a1[C1_OUT][64][64], g_a1[C1_OUT][64][64];
    static act_t  p1[C1_OUT][32][32], g_p1[C1_OUT][32][32];
    static act_t  a2[C2_OUT][32][32], g_a2[C2_OUT][32][32];
    static act_t  p2[C2_OUT][16][16], g_p2[C2_OUT][16][16];
    static act_t  a3[C3_OUT][16][16], g_a3[C3_OUT][16][16];
    static act_t  p3[C3_OUT][8][8],   g_p3[C3_OUT][8][8];
    static act_t  logits[FC_OUT],     g_logits[FC_OUT];
    static act_t  logits_top[FC_OUT];

    int total_bad = 0, correct = 0;
    for (int s = 0; s < NUM_SAMPLES; s++) {
        printf("sample %02d\n", s);
        if (!load(dir, s, "input",      "f32", in_f,     sizeof in_f))     return 1;
        if (!load(dir, s, "conv1_relu", "q16", g_a1,     sizeof g_a1))     return 1;
        if (!load(dir, s, "pool1",      "q16", g_p1,     sizeof g_p1))     return 1;
        if (!load(dir, s, "conv2_relu", "q16", g_a2,     sizeof g_a2))     return 1;
        if (!load(dir, s, "pool2",      "q16", g_p2,     sizeof g_p2))     return 1;
        if (!load(dir, s, "conv3_relu", "q16", g_a3,     sizeof g_a3))     return 1;
        if (!load(dir, s, "pool3",      "q16", g_p3,     sizeof g_p3))     return 1;
        if (!load(dir, s, "logits",     "q16", g_logits, sizeof g_logits)) return 1;

        // Quantize input: AP_RND = floor(x * 2^F + 0.5), AP_SAT to int16.
        for (int y = 0; y < 64; y++)
            for (int x = 0; x < 64; x++) {
                double v = floor((double)in_f[0][y][x] * (1 << INPUT_Q16_F) + 0.5);
                if (v >  32767) v =  32767;
                if (v < -32768) v = -32768;
                in_q[0][y][x] = (act_t)v;
            }

        // Layer-by-layer check: each layer is fed the GOLDEN input of the
        // previous stage, so a bug in one layer does not hide bugs in the next.
        conv1(in_q, a1);  total_bad += compare("conv1_relu", &a1[0][0][0], &g_a1[0][0][0], C1_OUT * 64 * 64);
        pool1(g_a1, p1);  total_bad += compare("pool1",      &p1[0][0][0], &g_p1[0][0][0], C1_OUT * 32 * 32);
        conv2(g_p1, a2);  total_bad += compare("conv2_relu", &a2[0][0][0], &g_a2[0][0][0], C2_OUT * 32 * 32);
        pool2(g_a2, p2);  total_bad += compare("pool2",      &p2[0][0][0], &g_p2[0][0][0], C2_OUT * 16 * 16);
        conv3(g_p2, a3);  total_bad += compare("conv3_relu", &a3[0][0][0], &g_a3[0][0][0], C3_OUT * 16 * 16);
        pool3(g_a3, p3);  total_bad += compare("pool3",      &p3[0][0][0], &g_p3[0][0][0], C3_OUT * 8 * 8);
        fc(g_p3, logits); total_bad += compare("fc_logits",  logits, g_logits, FC_OUT);
#ifdef CNN_FUSED_POOL
        conv1_pool(in_q, p1); total_bad += compare("conv1_pool", &p1[0][0][0], &g_p1[0][0][0], C1_OUT * 32 * 32);
        conv2_pool(g_p1, p2); total_bad += compare("conv2_pool", &p2[0][0][0], &g_p2[0][0][0], C2_OUT * 16 * 16);
        conv3_pool(g_p2, p3); total_bad += compare("conv3_pool", &p3[0][0][0], &g_p3[0][0][0], C3_OUT * 8 * 8);
#endif

        // End-to-end through the top-level function (what HLS synthesizes).
        cnn_inference(in_q, logits_top);
        total_bad += compare("end-to-end", logits_top, g_logits, FC_OUT);
        int pred = 0;
        for (int i = 1; i < FC_OUT; i++) if (logits_top[i] > logits_top[pred]) pred = i;
        int label = (s % 6);   // samples.txt: ids 0-5 and 6-11 are classes 0..5 in order
        if (pred == label) correct++;
        printf("  predicted class %d, label %d\n", pred, label);
    }
    printf("\n%d/%d samples classified correctly, %d element mismatches total -> %s\n",
           correct, NUM_SAMPLES, total_bad, total_bad ? "TEST FAILED" : "TEST PASSED");
    return total_bad ? 1 : 0;
}
