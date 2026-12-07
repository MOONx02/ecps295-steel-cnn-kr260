#define _POSIX_C_SOURCE 200809L
/* Multi-core CPU baseline: same cnn_forward_* math as test_ref, OpenMP over
 * independent images. Reports wall-clock ms/image with 1..N threads.
 * Build: make test_ref_mt
 * Run:   OMP_NUM_THREADS=4 ./test_ref_mt artifacts/export 200
 */
#include "cnn_ref.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static int read_f32(const char *path, float *buffer, size_t count)
{
    FILE *file = fopen(path, "rb");
    size_t i;
    if (!file) { perror(path); return 0; }
    for (i = 0; i < count; ++i) {
        unsigned char b[4];
        uint32_t bits;
        if (fread(b, 1, 4, file) != 4) { fclose(file); return 0; }
        bits = (uint32_t)b[0] | ((uint32_t)b[1] << 8) |
               ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
        memcpy(&buffer[i], &bits, 4);
    }
    fclose(file);
    return 1;
}

static double seconds_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

static void time_mode(const char *name, int threads, long repeats,
                      const float *input, int use_q16)
{
    double start, elapsed;
    long r;
    volatile double checksum = 0.0;
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif
    /* Warm up */
#ifdef _OPENMP
#pragma omp parallel
    {
        CnnFloatTrace out_f;
        CnnFixedTrace out_q;
        if (use_q16) cnn_forward_q16(input, &out_q);
        else cnn_forward_float(input, &out_f);
    }
#else
    {
        CnnFloatTrace out_f;
        CnnFixedTrace out_q;
        if (use_q16) cnn_forward_q16(input, &out_q);
        else cnn_forward_float(input, &out_f);
    }
#endif
    start = seconds_now();
#ifdef _OPENMP
#pragma omp parallel reduction(+:checksum)
    {
        CnnFloatTrace out_f;
        CnnFixedTrace out_q;
        int tid = omp_get_thread_num();
        int nthr = omp_get_num_threads();
        long mine = 0;
        /* Split repeats across threads (each does full independent inferences). */
        for (r = tid; r < repeats; r += nthr) {
            if (use_q16) {
                cnn_forward_q16(input, &out_q);
                checksum += out_q.logits[r % 6];
            } else {
                cnn_forward_float(input, &out_f);
                checksum += out_f.logits[r % 6];
            }
            ++mine;
        }
        (void)mine;
    }
#else
    {
        CnnFloatTrace out_f;
        CnnFixedTrace out_q;
        for (r = 0; r < repeats; ++r) {
            if (use_q16) {
                cnn_forward_q16(input, &out_q);
                checksum += out_q.logits[r % 6];
            } else {
                cnn_forward_float(input, &out_f);
                checksum += out_f.logits[r % 6];
            }
        }
    }
#endif
    elapsed = seconds_now() - start;
    printf("%s threads=%d repeats=%ld: %.6f ms/image (wall), checksum=%.3f"
#ifdef _OPENMP
           " omp_max=%d"
#endif
           "\n",
           name, threads, repeats, elapsed * 1000.0 / (double)repeats, (double)checksum
#ifdef _OPENMP
           , omp_get_max_threads()
#endif
           );
}

int main(int argc, char **argv)
{
    const char *dir = argc > 1 ? argv[1] : "artifacts/export";
    long repeats = 200;
    char path[512];
    static float input[64 * 64];
    int t;

    if (argc > 2) {
        char *end;
        errno = 0;
        repeats = strtol(argv[2], &end, 10);
        if (errno || *end || repeats < 1) {
            fprintf(stderr, "Usage: %s [export_dir] [repeats]\n", argv[0]);
            return 2;
        }
    }

    snprintf(path, sizeof path, "%s/sample_000_input_f32.bin", dir);
    if (!read_f32(path, input, 64 * 64)) return 1;

    printf("Multi-core CPU baseline (independent full inferences per thread)\n");
#ifdef _OPENMP
    printf("OpenMP enabled, hardware threads available=%d\n", omp_get_num_procs());
#else
    puts("OpenMP NOT enabled — rebuild with -fopenmp");
#endif

    for (t = 1; t <= 4; ++t) {
        time_mode("float", t, repeats, input, 0);
        time_mode("Q16  ", t, repeats, input, 1);
    }
    return 0;
}
