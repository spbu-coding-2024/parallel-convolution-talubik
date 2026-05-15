/* gpu_bench.c — compare CPU vs naive-GPU vs tiled-GPU on a single image. */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "convolution/convolution.h"
#include "image/image.h"
#include "gpu/convolution_gpu.h"
#include "gpu/gpu_ctx.h"

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static Kernel make_gaussian(int size)
{
    float *data  = malloc(size * size * sizeof(float));
    float  sigma = size / 6.0f;
    int    half  = size / 2;
    float  sum   = 0.0f;
    for (int y = 0; y < size; y++)
        for (int x = 0; x < size; x++) {
            float dx = x - half, dy = y - half;
            data[y * size + x] = expf(-(dx * dx + dy * dy) / (2.0f * sigma * sigma));
            sum += data[y * size + x];
        }
    for (int i = 0; i < size * size; i++) data[i] /= sum;
    return (Kernel){ data, size };
}

static void usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s -i IMAGE -K KSIZE [-j CPU_THREADS] [-w WARMUP] [-r RUNS] [-L LABEL]\n"
            "  -i IMAGE     input image (grayscale conversion)\n"
            "  -K N         gaussian kernel size NxN (odd)\n"
            "  -j N         CPU threads for parallel baseline (default: 8)\n"
            "  -w N         warmup runs (default: 3)\n"
            "  -r N         measured runs (default: 100)\n"
            "  -S US        microseconds to sleep between GPU calls (default: 2000)\n"
            "  -L LABEL     CSV label column (default: bench)\n",
            prog);
    exit(1);
}

static double bench_cpu_par(const FloatImage *src, const Kernel *kern, int threads,
                            int warmup, int runs)
{
    for (int i = 0; i < warmup; i++) {
        FloatImage dst = convolve_float_par(src, kern, PAD_REPLICATE, threads, PAR_ROW, 0, 0);
        image_float_free(&dst);
    }
    double t0 = now_sec();
    for (int i = 0; i < runs; i++) {
        FloatImage dst = convolve_float_par(src, kern, PAD_REPLICATE, threads, PAR_ROW, 0, 0);
        image_float_free(&dst);
    }
    return (now_sec() - t0) * 1000.0 / runs;
}

static double bench_gpu(const FloatImage *src, const Kernel *kern, GpuExec *exec,
                        GpuKernelMode mode, int warmup, int runs, int sleep_us)
{
    for (int i = 0; i < warmup; i++) {
        FloatImage dst = convolve_float_gpu_exec_mode(src, kern, PAD_REPLICATE, exec, mode);
        image_float_free(&dst);
        if (sleep_us) usleep(sleep_us);
    }
    double total_sleep = 0.0;
    double t0 = now_sec();
    for (int i = 0; i < runs; i++) {
        FloatImage dst = convolve_float_gpu_exec_mode(src, kern, PAD_REPLICATE, exec, mode);
        image_float_free(&dst);
        if (sleep_us && i + 1 < runs) {
            usleep(sleep_us);
            total_sleep += sleep_us * 1e-6;
        }
    }
    double elapsed = (now_sec() - t0) - total_sleep;
    return elapsed * 1000.0 / runs;
}

int main(int argc, char **argv)
{
    const char *path     = NULL;
    const char *label    = "bench";
    int         ksize    = 0;
    int         threads  = 8;
    int         warmup   = 3;
    int         runs     = 100;
    int         sleep_us = 2000;  /* breathing room for iGPU compositor */

    for (int i = 1; i < argc; i++) {
        if      (strcmp(argv[i], "-i") == 0 && i+1 < argc) path     = argv[++i];
        else if (strcmp(argv[i], "-K") == 0 && i+1 < argc) ksize    = atoi(argv[++i]);
        else if (strcmp(argv[i], "-j") == 0 && i+1 < argc) threads  = atoi(argv[++i]);
        else if (strcmp(argv[i], "-w") == 0 && i+1 < argc) warmup   = atoi(argv[++i]);
        else if (strcmp(argv[i], "-r") == 0 && i+1 < argc) runs     = atoi(argv[++i]);
        else if (strcmp(argv[i], "-S") == 0 && i+1 < argc) sleep_us = atoi(argv[++i]);
        else if (strcmp(argv[i], "-L") == 0 && i+1 < argc) label    = argv[++i];
        else usage(argv[0]);
    }
    if (!path || ksize <= 0 || ksize % 2 == 0) usage(argv[0]);

    GrayImage gray = image_load_gray(path);
    if (!gray.data) { fprintf(stderr, "cannot load %s\n", path); return 1; }
    FloatImage src = image_to_float(&gray);
    image_free(&gray);

    Kernel kern = make_gaussian(ksize);

    GpuExec *exec = gpu_exec_create();
    if (!exec) { fprintf(stderr, "gpu_exec_create failed\n"); free(kern.data); image_float_free(&src); return 1; }

    fprintf(stderr, "[%s] %dx%d  kernel=%dx%d  threads=%d  warmup=%d  runs=%d  sleep=%dus\n",
            label, src.width, src.height, ksize, ksize, threads, warmup, runs, sleep_us);

    printf("label,config,mean_ms,speedup\n");

    fprintf(stderr, "  cpu_par...\n");
    double cpu_ms = bench_cpu_par(&src, &kern, threads, warmup, runs);
    printf("%s,cpu_par,%.3f,1.0000\n", label, cpu_ms);
    fprintf(stderr, "  cpu_par:   %.2f ms (baseline)\n", cpu_ms);

    fprintf(stderr, "  gpu_naive...\n");
    double naive_ms = bench_gpu(&src, &kern, exec, GPU_KERNEL_NAIVE, warmup, runs, sleep_us);
    printf("%s,gpu_naive,%.3f,%.4f\n", label, naive_ms, cpu_ms / naive_ms);
    fprintf(stderr, "  gpu_naive: %.2f ms (speedup %.2fx)\n", naive_ms, cpu_ms / naive_ms);

    fprintf(stderr, "  gpu_tiled...\n");
    double tiled_ms = bench_gpu(&src, &kern, exec, GPU_KERNEL_TILED, warmup, runs, sleep_us);
    printf("%s,gpu_tiled,%.3f,%.4f\n", label, tiled_ms, cpu_ms / tiled_ms);
    fprintf(stderr, "  gpu_tiled: %.2f ms (speedup %.2fx)\n", tiled_ms, cpu_ms / tiled_ms);

    gpu_exec_destroy(exec);
    gpu_shutdown();
    free(kern.data);
    image_float_free(&src);
    return 0;
}
