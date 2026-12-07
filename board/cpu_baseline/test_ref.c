#define _POSIX_C_SOURCE 200809L
#include "cnn_ref.h"
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define STAGE_COUNT 7
static const char *stage_names[STAGE_COUNT] = {
    "conv1_relu", "pool1", "conv2_relu", "pool2", "conv3_relu", "pool3", "logits"
};
static const size_t stage_sizes[STAGE_COUNT] = {
    8*64*64, 8*32*32, 16*32*32, 16*16*16, 32*16*16, 32*8*8, 6
};

/* Decode little-endian fixtures explicitly, rather than assuming host byte order. */
static int read_values(const char *path, void *buffer, size_t count, int is_float)
{
    FILE *file = fopen(path, "rb");
    size_t i;
    if (!file) { perror(path); return 0; }
    for (i = 0; i < count; ++i) {
        unsigned char b[4];
        size_t bytes = is_float ? 4 : 2;
        if (fread(b, 1, bytes, file) != bytes) {
            fprintf(stderr, "Short read: %s\n", path); fclose(file); return 0;
        }
        if (is_float) {
            uint32_t bits = (uint32_t)b[0] | ((uint32_t)b[1]<<8) |
                            ((uint32_t)b[2]<<16) | ((uint32_t)b[3]<<24);
            memcpy(&((float *)buffer)[i], &bits, sizeof(bits));
        } else {
            uint32_t bits = (uint32_t)b[0] | ((uint32_t)b[1]<<8);
            ((int16_t *)buffer)[i] = (int16_t)(bits < 32768 ? (int32_t)bits : (int32_t)bits-65536);
        }
    }
    if (fgetc(file) != EOF || ferror(file)) {
        fprintf(stderr, "Wrong file size/read error: %s\n", path); fclose(file); return 0;
    }
    fclose(file); return 1;
}

static double seconds_now(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) { perror("clock_gettime"); exit(2); }
    return (double)t.tv_sec + (double)t.tv_nsec/1.0e9;
}

static int float_argmax(const float *a)
{
    int best=0, i;
    for (i=1; i<6; ++i) if (a[i]>a[best]) best=i;
    return best;
}
static int fixed_argmax(const int16_t *a)
{
    int best=0, i;
    for (i=1; i<6; ++i) if (a[i]>a[best]) best=i;
    return best;
}

int main(int argc, char **argv)
{
    const char *dir = argc > 1 ? argv[1] : "artifacts/export";
    long repeats = 20;
    char path[4096];
    FILE *samples;
    int id, label, expected_float, expected_fixed, fields;
    int total=0, correct_float=0, correct_fixed=0, agreements_float=0, agreements_fixed=0;
    int failed=0, s;
    long r;
    size_t i;
    size_t mismatches_f[STAGE_COUNT]={0}, mismatches_q[STAGE_COUNT]={0};
    double maximum_f[STAGE_COUNT]={0};
    /* Static storage keeps large traces off the ARM process's stack. */
    static CnnFloatTrace output_f;
    static CnnFixedTrace output_q;
    static float input[64*64], timing_input[64*64], golden_f[8*64*64];
    static int16_t golden_q[8*64*64];
    float *stages_f[STAGE_COUNT] = {output_f.conv1_relu, output_f.pool1, output_f.conv2_relu,
        output_f.pool2, output_f.conv3_relu, output_f.pool3, output_f.logits};
    int16_t *stages_q[STAGE_COUNT] = {output_q.conv1_relu, output_q.pool1, output_q.conv2_relu,
        output_q.pool2, output_q.conv3_relu, output_q.pool3, output_q.logits};
    double start, elapsed_float, elapsed_fixed;
    volatile double checksum = 0.0;
    if (argc > 3) { fprintf(stderr,"Usage: %s [export_dir] [timing_repeats]\n",argv[0]); return 2; }
    if (argc > 2) {
        char *end;
        errno=0; repeats=strtol(argv[2], &end, 10);
        if (errno || *end || repeats<1 || repeats>1000000) {
            fprintf(stderr,"timing_repeats must be 1..1000000\n"); return 2;
        }
    }
    if (sizeof(float)!=4) { fprintf(stderr,"Requires IEEE binary32 float\n"); return 2; }
    /* Positive and negative exact half-ties, and signed saturation boundaries. */
    if (cnn_requantize_q16(3,1,0)!=2 || cnn_requantize_q16(-3,1,0)!=-1 ||
        cnn_requantize_q16(-1,1,0)!=0 || cnn_requantize_q16(1,1,0)!=1 ||
        cnn_requantize_q16(70000,0,0)!=32767 || cnn_requantize_q16(-70000,0,0)!=-32768) {
        fprintf(stderr,"FAIL rounding/saturation unit tests\n"); return 1;
    }
    puts("PASS rounding/saturation unit tests");
    if (snprintf(path,sizeof(path),"%s/samples.txt",dir) >= (int)sizeof(path)) return 2;
    samples=fopen(path,"r");
    if (!samples) { perror(path); return 2; }
    while ((fields=fscanf(samples,"%d %d %d %d",&id,&label,&expected_float,&expected_fixed))==4) {
        if (id<0 || label<0 || label>5) { fclose(samples); return 2; }
        if (snprintf(path,sizeof(path),"%s/sample_%03d_input_f32.bin",dir,id) >= (int)sizeof(path)) return 2;
        if (!read_values(path,input,64*64,1)) { fclose(samples); return 2; }
        if (!total) memcpy(timing_input,input,sizeof(input));
        cnn_forward_float(input,&output_f);
        cnn_forward_q16(input,&output_q);
        correct_float += float_argmax(output_f.logits)==label;
        correct_fixed += fixed_argmax(output_q.logits)==label;
        agreements_float += float_argmax(output_f.logits)==expected_float;
        agreements_fixed += fixed_argmax(output_q.logits)==expected_fixed;
        for (s=0; s<STAGE_COUNT; ++s) {
            if (snprintf(path,sizeof(path),"%s/sample_%03d_%s_f32.bin",dir,id,stage_names[s]) >= (int)sizeof(path)) return 2;
            if (!read_values(path,golden_f,stage_sizes[s],1)) { fclose(samples); return 2; }
            for (i=0; i<stage_sizes[s]; ++i) {
                double error=fabs((double)stages_f[s][i]-golden_f[i]);
                if (error>maximum_f[s]) maximum_f[s]=error;
                /* Float loops and PyTorch may associate sums differently. */
                if (!isfinite(stages_f[s][i]) || !isfinite(golden_f[i]) ||
                    error>1e-4+1e-4*fabs((double)golden_f[i])) ++mismatches_f[s];
            }
            if (snprintf(path,sizeof(path),"%s/sample_%03d_%s_q16.bin",dir,id,stage_names[s]) >= (int)sizeof(path)) return 2;
            if (!read_values(path,golden_q,stage_sizes[s],0)) { fclose(samples); return 2; }
            for (i=0; i<stage_sizes[s]; ++i) {
                if (stages_q[s][i]!=golden_q[i]) ++mismatches_q[s];
            }
        }
        ++total;
    }
    fclose(samples);
    if (fields!=EOF || !total) { fprintf(stderr,"Malformed or empty samples.txt\n"); return 2; }
    for (s=0; s<STAGE_COUNT; ++s) {
        printf("%s %-12s float max_abs=%.9g mismatches=%zu; Q16 exact mismatches=%zu\n",
               (mismatches_f[s] || mismatches_q[s]) ? "FAIL" : "PASS", stage_names[s],
               maximum_f[s],mismatches_f[s],mismatches_q[s]);
        failed |= mismatches_f[s]!=0 || mismatches_q[s]!=0;
    }
    printf("Sample accuracy: float %d/%d (%.4f%%); Q16 %d/%d (%.4f%%)\n",
           correct_float,total,100.0*correct_float/total,correct_fixed,total,100.0*correct_fixed/total);
    printf("Python/C predicted-class agreement: float %d/%d; Q16 %d/%d\n",
           agreements_float,total,agreements_fixed,total);
    failed |= agreements_float!=total || agreements_fixed!=total;
    /* Warm up, then time inference ONLY (no fixture I/O or comparisons). */
    for (r=0; r<3; ++r) { cnn_forward_float(timing_input,&output_f); cnn_forward_q16(timing_input,&output_q); }
    start=seconds_now();
    for (r=0; r<repeats; ++r) { cnn_forward_float(timing_input,&output_f); checksum+=output_f.logits[r%6]; }
    elapsed_float=seconds_now()-start;
    start=seconds_now();
    for (r=0; r<repeats; ++r) { cnn_forward_q16(timing_input,&output_q); checksum+=output_q.logits[r%6]; }
    elapsed_fixed=seconds_now()-start;
    printf("CPU inference-only timing, %ld repeats of first image: float %.6f ms/image; Q16 %.6f ms/image (checksum %.3f)\n",
           repeats,elapsed_float*1000.0/(double)repeats,elapsed_fixed*1000.0/(double)repeats,(double)checksum);
    puts(failed ? "FAIL" : "PASS: all layers and predictions match Python fixtures");
    return failed ? 1 : 0;
}
