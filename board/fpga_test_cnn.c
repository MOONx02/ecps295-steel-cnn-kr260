/* KR260 userspace test for cnn_inference HLS IP (opt_v2).
 * - Loads bitstream with fpgautil
 * - MMIO via /dev/mem at 0xA0000000
 * - DMA buffers via /dev/dma_heap/linux,cma (phys contiguous)
 *
 * Build (static aarch64):
 *   aarch64-none-linux-gnu-gcc -O2 -static -o fpga_test_cnn fpga_test_cnn.c
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define CTRL_BASE 0xA0000000ULL
#define CTRL_SIZE 0x10000ULL
#define ADDR_AP_CTRL 0x00
#define ADDR_IN_R    0x10
#define ADDR_OUT_R   0x1c
#define IMG 64
#define IN_N (IMG * IMG)
#define OUT_N 6
#define INPUT_Q16_F 14

/* linux dma-heap */
struct dma_heap_allocation_data {
    uint64_t len;
    uint32_t fd;
    uint32_t fd_flags;
    uint64_t heap_flags;
};
#define DMA_HEAP_IOC_MAGIC 'H'
#define DMA_HEAP_IOCTL_ALLOC _IOWR(DMA_HEAP_IOC_MAGIC, 0x0, struct dma_heap_allocation_data)

static volatile uint32_t *ctrl;

static void mmio_w32(uint32_t off, uint32_t v) { ctrl[off / 4] = v; }
static uint32_t mmio_r32(uint32_t off) { return ctrl[off / 4]; }

static void mmio_w64(uint32_t off, uint64_t v) {
    mmio_w32(off, (uint32_t)(v & 0xffffffffu));
    mmio_w32(off + 4, (uint32_t)(v >> 32));
}

static int read_f32(const char *path, float *buf, size_t n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return -1; }
    for (size_t i = 0; i < n; i++) {
        unsigned char b[4];
        if (fread(b, 1, 4, f) != 4) { fclose(f); return -1; }
        uint32_t u = (uint32_t)b[0] | ((uint32_t)b[1] << 8) |
                     ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
        memcpy(&buf[i], &u, 4);
    }
    fclose(f);
    return 0;
}

static int read_i16(const char *path, int16_t *buf, size_t n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return -1; }
    for (size_t i = 0; i < n; i++) {
        unsigned char b[2];
        if (fread(b, 1, 2, f) != 2) { fclose(f); return -1; }
        uint32_t u = (uint32_t)b[0] | ((uint32_t)b[1] << 8);
        buf[i] = (int16_t)(u < 32768 ? (int32_t)u : (int32_t)u - 65536);
    }
    fclose(f);
    return 0;
}

static void quantize_input(const float *in, int16_t *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        double v = floor((double)in[i] * (1 << INPUT_Q16_F) + 0.5);
        if (v > 32767) v = 32767;
        if (v < -32768) v = -32768;
        out[i] = (int16_t)v;
    }
}

static uint64_t fd_phys_addr(int fd) {
    char path[64];
    snprintf(path, sizeof path, "/proc/self/fdinfo/%d", fd);
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char line[256];
    uint64_t phys = 0;
    while (fgets(line, sizeof line, f)) {
        if (sscanf(line, "pfn: %llx", (unsigned long long *)&phys) == 1 ||
            sscanf(line, "address: %llx", (unsigned long long *)&phys) == 1) {
            /* dma-buf fdinfo may not expose phys; fallback below */
        }
    }
    fclose(f);
    return phys;
}

/* Parse phys addr from sysfs dma-buf or pagemap of mapped VA. */
static uint64_t va_to_phys(void *va) {
    uint64_t page_size = (uint64_t)sysconf(_SC_PAGESIZE);
    uint64_t vaddr = (uint64_t)va;
    uint64_t vpn = vaddr / page_size;
    int fd = open("/proc/self/pagemap", O_RDONLY);
    if (fd < 0) return 0;
    uint64_t entry = 0;
    if (lseek(fd, (off_t)(vpn * 8), SEEK_SET) < 0 ||
        read(fd, &entry, 8) != 8) {
        close(fd);
        return 0;
    }
    close(fd);
    if (!(entry & (1ULL << 63))) return 0; /* not present */
    uint64_t pfn = entry & ((1ULL << 55) - 1);
    return pfn * page_size + (vaddr % page_size);
}

#ifndef MAP_HUGETLB
#define MAP_HUGETLB 0x40000
#endif
#ifndef MAP_HUGE_2MB
#define MAP_HUGE_2MB (21 << 26)
#endif

static void cache_clean_invalidate(void *va, size_t len) {
    /* HP ports are non-coherent with CPU caches on ZynqMP. */
    __builtin___clear_cache((char *)va, (char *)va + len);
}

/* Physically contiguous buffer via 2MB hugetlb (pagemap exposes PFN). */
static int cma_alloc(size_t len, void **vapp, uint64_t *physp, int *fdp) {
    const size_t huge = 2ULL * 1024 * 1024;
    size_t need = (len + huge - 1) & ~(huge - 1);
    (void)fd_phys_addr;

    /* Ensure some hugepages exist (best-effort; may already be reserved). */
    {
        FILE *f = fopen("/proc/sys/vm/nr_hugepages", "r+");
        if (f) {
            unsigned long n = 0;
            if (fscanf(f, "%lu", &n) == 1 && n < 4) {
                rewind(f);
                fprintf(f, "8\n");
                fflush(f);
            }
            fclose(f);
        }
    }

    void *va = mmap(NULL, need, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_2MB, -1, 0);
    if (va == MAP_FAILED) {
        perror("mmap hugetlb");
        fprintf(stderr, "hint: echo 8 | sudo tee /proc/sys/vm/nr_hugepages\n");
        return -1;
    }
    memset(va, 0, need);
    uint64_t phys = va_to_phys(va);
    if (!phys) {
        fprintf(stderr, "hugetlb pagemap PFN unavailable (need root)\n");
        munmap(va, need);
        return -1;
    }
    *vapp = va;
    *physp = phys;
    *fdp = -1;
    fprintf(stderr, "hugetlb buffer va=%p phys=0x%llx len=%zu\n", va,
            (unsigned long long)phys, need);
    return (int)need;
}

static int run_once(uint64_t in_phys, uint64_t out_phys) {
    mmio_w64(ADDR_IN_R, in_phys);
    mmio_w64(ADDR_OUT_R, out_phys);
    mmio_w32(ADDR_AP_CTRL, 0x1);
    for (int spins = 0; spins < 100000000; spins++) {
        uint32_t c = mmio_r32(ADDR_AP_CTRL);
        if (c & 0x2) return 0; /* done */
    }
    fprintf(stderr, "timeout waiting for ap_done (ctrl=0x%x in=0x%llx out=0x%llx)\n",
            mmio_r32(ADDR_AP_CTRL), (unsigned long long)in_phys,
            (unsigned long long)out_phys);
    return -1;
}

int main(int argc, char **argv) {
    const char *export_dir = (argc > 1) ? argv[1] : "export";
    const char *bitbin = (argc > 2) ? argv[2] : "cnn_opt_v2.bit.bin";
    int timed = (argc > 3) ? atoi(argv[3]) : 50;

    /* Load PL bitstream unless bitbin is "-" (already loaded via xmutil). */
    if (strcmp(bitbin, "-") != 0) {
        char cmd[768];
        int rc = -1;
        if (access("/usr/bin/fpgautil", X_OK) == 0 ||
            access("/usr/sbin/fpgautil", X_OK) == 0 ||
            access("/sbin/fpgautil", X_OK) == 0) {
            snprintf(cmd, sizeof cmd, "fpgautil -b %s", bitbin);
            fprintf(stderr, "Loading bitstream: %s\n", cmd);
            rc = system(cmd);
        }
        if (rc != 0) {
            snprintf(cmd, sizeof cmd,
                     "cp -f '%s' /lib/firmware/cnn_opt_v2.bit.bin && "
                     "echo 0 > /sys/class/fpga_manager/fpga0/flags && "
                     "echo cnn_opt_v2.bit.bin > /sys/class/fpga_manager/fpga0/firmware",
                     bitbin);
            fprintf(stderr, "Loading via fpga_manager: %s\n", cmd);
            rc = system(cmd);
            if (rc != 0)
                fprintf(stderr, "bitstream load failed (rc=%d); continuing if already programmed\n", rc);
        }
    } else {
        fprintf(stderr, "Skipping bitstream load (already programmed)\n");
    }
    {
        FILE *st = fopen("/sys/class/fpga_manager/fpga0/state", "r");
        if (st) {
            char buf[64] = {0};
            if (fgets(buf, sizeof buf, st))
                fprintf(stderr, "fpga_manager state: %s", buf);
            fclose(st);
        }
    }
    usleep(200000);

    int memfd = open("/dev/mem", O_RDWR | O_SYNC);
    if (memfd < 0) { perror("open /dev/mem"); return 1; }
    void *map = mmap(NULL, CTRL_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, memfd, CTRL_BASE);
    if (map == MAP_FAILED) { perror("mmap ctrl"); return 1; }
    ctrl = (volatile uint32_t *)map;

    void *in_va = NULL, *out_va = NULL;
    uint64_t in_phys = 0, out_phys = 0;
    int in_fd = -1, out_fd = -1;
    if (cma_alloc(IN_N * sizeof(int16_t), &in_va, &in_phys, &in_fd) < 0) return 1;
    if (cma_alloc(OUT_N * sizeof(int16_t), &out_va, &out_phys, &out_fd) < 0) return 1;

    float *tmpf = malloc(IN_N * sizeof(float));
    int16_t *golden = malloc(OUT_N * sizeof(int16_t));
    int mismatches = 0, correct = 0;

    for (int s = 0; s < 12; s++) {
        char ipath[512], gpath[512];
        snprintf(ipath, sizeof ipath, "%s/sample_%03d_input_f32.bin", export_dir, s);
        snprintf(gpath, sizeof gpath, "%s/sample_%03d_logits_q16.bin", export_dir, s);
        if (read_f32(ipath, tmpf, IN_N) || read_i16(gpath, golden, OUT_N)) return 1;
        quantize_input(tmpf, (int16_t *)in_va, IN_N);
        cache_clean_invalidate(in_va, IN_N * sizeof(int16_t));
        memset(out_va, 0, OUT_N * sizeof(int16_t));
        cache_clean_invalidate(out_va, OUT_N * sizeof(int16_t));
        __sync_synchronize();
        run_once(in_phys, out_phys);
        __sync_synchronize();
        cache_clean_invalidate(out_va, OUT_N * sizeof(int16_t));
        int16_t *got = (int16_t *)out_va;
        int maxd = 0, pred = 0, gpred = 0;
        for (int i = 0; i < OUT_N; i++) {
            int d = abs((int)got[i] - (int)golden[i]);
            if (d > maxd) maxd = d;
            if (got[i] > got[pred]) pred = i;
            if (golden[i] > golden[gpred]) gpred = i;
        }
        if (pred == gpred) correct++;
        if (maxd != 0) {
            mismatches++;
            printf("sample %02d: FAIL max|diff|=%d\n", s, maxd);
        } else {
            printf("sample %02d: ok  pred=%d\n", s, pred);
        }
    }

    /* timing on sample 0 */
    {
        char ipath[512];
        snprintf(ipath, sizeof ipath, "%s/sample_000_input_f32.bin", export_dir);
        read_f32(ipath, tmpf, IN_N);
        quantize_input(tmpf, (int16_t *)in_va, IN_N);
        cache_clean_invalidate(in_va, IN_N * sizeof(int16_t));
        for (int i = 0; i < 3; i++) run_once(in_phys, out_phys);
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int i = 0; i < timed; i++) run_once(in_phys, out_phys);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double ms = (t1.tv_sec - t0.tv_sec) * 1000.0 +
                    (t1.tv_nsec - t0.tv_nsec) / 1e6;
        printf("timed %d inferences: %.3f ms/image (PS handoff + PL)\n",
               timed, ms / timed);
    }

    printf("%d/12 classified correctly, %d samples with element mismatches\n",
           correct, mismatches);
    return mismatches ? 1 : 0;
}
