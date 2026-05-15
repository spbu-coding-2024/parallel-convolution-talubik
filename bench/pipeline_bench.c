#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <dirent.h>

#include "convolution/convolution.h"
#include "filters/kernels.h"
#include "image/image.h"
#include "pipeline/pipeline.h"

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
    for (int i = 0; i < size * size; i++)
        data[i] /= sum;
    return (Kernel){ data, size };
}

static void usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s -B INPUT_DIR -O OUTPUT_DIR [-k KERNEL] [-K SIZE]\n"
            "         [-n REPEAT] [-w WARMUP] [-r RUNS] [-j MAX_WORKERS] [-L LABEL]\n"
            "  -B DIR        input directory with images\n"
            "  -O DIR        output directory\n"
            "  -k KERNEL     kernel name (default: gaussian_blur)\n"
            "  -K N          generate gaussian kernel of size NxN (overrides -k)\n"
            "  -n N          repeat image list N times per run (default: 1)\n"
            "  -w N          warmup runs before measuring (default: 2)\n"
            "  -r N          measured runs (default: 100)\n"
            "  -j N          max workers to test (default: 8, tested as 1,2,4,...)\n"
            "  -L LABEL      label column in CSV output (default: bench)\n",
            prog);
    exit(1);
}

static void build_paths(char **base_in, char **base_out, int base_n, int repeat,
                        char ***out_in, char ***out_out, int *out_n)
{
    int total = base_n * repeat;
    *out_in   = malloc(total * sizeof(char *));
    *out_out  = malloc(total * sizeof(char *));
    *out_n    = total;
    for (int r = 0; r < repeat; r++)
        for (int i = 0; i < base_n; i++) {
            (*out_in) [r * base_n + i] = base_in [i];
            (*out_out)[r * base_n + i] = base_out[i];
        }
}

static double run_naive_once(char **in_paths, char **out_paths, int n,
                             const Kernel *kernel, PadMode pad)
{
    double t0 = now_sec();
    for (int i = 0; i < n; i++) {
        int channels = image_channels(in_paths[i]);
        if (channels <= 0) continue;

        if (channels >= 3) {
            ColorImage src = image_load_color(in_paths[i]);
            ColorImage dst = convolve_color(&src, kernel, pad);
            image_save_color(out_paths[i], &dst);
            image_color_free(&src);
            image_color_free(&dst);
        } else {
            GrayImage  gray = image_load_gray(in_paths[i]);
            FloatImage src  = image_to_float(&gray);
            image_free(&gray);
            FloatImage dst  = convolve_float(&src, kernel, pad);
            GrayImage  out  = image_to_gray(&dst);
            image_save_gray(out_paths[i], &out);
            image_float_free(&src);
            image_float_free(&dst);
            image_free(&out);
        }
    }
    return (now_sec() - t0) * 1000.0;
}

static double run_pipeline_once(char **in_paths, char **out_paths, int n,
                                const Kernel *kernel, PadMode pad,
                                int workers, int n_writers, int queue_cap)
{
    PipelineConfig cfg = {
        .in_paths           = in_paths,
        .out_paths          = out_paths,
        .n_images           = n,
        .kernel             = kernel,
        .pad                = pad,
        .n_workers          = workers,
        .n_writers          = n_writers,
        .threads_per_worker = 1,
        .par_mode           = PAR_ROW,
        .tile_h             = 32,
        .tile_w             = 32,
        .queue_capacity     = queue_cap,
    };
    double t0 = now_sec();
    pipeline_run(&cfg);
    return (now_sec() - t0) * 1000.0;
}

static double bench_naive(char **in, char **out, int n, const Kernel *k, PadMode pad,
                          int warmup, int runs)
{
    for (int i = 0; i < warmup; i++)
        run_naive_once(in, out, n, k, pad);
    double sum = 0.0;
    for (int i = 0; i < runs; i++)
        sum += run_naive_once(in, out, n, k, pad);
    return sum / runs;
}

static double bench_pipeline(char **in, char **out, int n, const Kernel *k, PadMode pad,
                             int workers, int n_writers, int queue_cap, int warmup, int runs)
{
    for (int i = 0; i < warmup; i++)
        run_pipeline_once(in, out, n, k, pad, workers, n_writers, queue_cap);
    double sum = 0.0;
    for (int i = 0; i < runs; i++)
        sum += run_pipeline_once(in, out, n, k, pad, workers, n_writers, queue_cap);
    return sum / runs;
}

static int collect_images(const char *dir, char ***out_in, char ***out_out,
                          const char *out_dir)
{
    DIR *d = opendir(dir);
    if (!d) { perror(dir); return -1; }

    int    cap = 64, n = 0;
    char **in  = malloc(cap * sizeof(char *));
    char **out = malloc(cap * sizeof(char *));

    struct dirent *e;
    while ((e = readdir(d))) {
        const char *name = e->d_name;
        int         nlen = strlen(name);
        if (nlen < 4) continue;
        const char *ext = name + nlen - 4;
        if (strcmp(ext, ".jpg") != 0 && strcmp(ext, ".png") != 0 &&
            strcmp(ext, ".bmp") != 0 && strcmp(name + nlen - 5, ".jpeg") != 0)
            continue;

        if (n == cap) {
            cap *= 2;
            in  = realloc(in,  cap * sizeof(char *));
            out = realloc(out, cap * sizeof(char *));
        }

        int   ilen   = strlen(dir) + 1 + nlen + 1;
        char *inpath = malloc(ilen);
        snprintf(inpath, ilen, "%s/%s", dir, name);
        in[n] = inpath;

        int   olen    = strlen(out_dir) + 1 + nlen + 1;
        char *outpath = malloc(olen);
        snprintf(outpath, olen, "%s/%s", out_dir, name);
        out[n] = outpath;

        n++;
    }
    closedir(d);
    *out_in  = in;
    *out_out = out;
    return n;
}

int main(int argc, char **argv)
{
    const char *in_dir  = NULL;
    const char *out_dir = NULL;
    const char *kname   = "gaussian_blur";
    const char *label   = "bench";
    int         ksize     = 0;
    int         repeat    = 1;
    int         warmup    = 2;
    int         runs      = 100;
    int         min_w     = 1;
    int         max_w     = 8;
    int         queue_cap = 16;
    int         n_writers = 0; /* 0 = match worker count */

    for (int i = 1; i < argc; i++) {
        if      (strcmp(argv[i], "-B") == 0 && i+1 < argc) in_dir  = argv[++i];
        else if (strcmp(argv[i], "-O") == 0 && i+1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "-k") == 0 && i+1 < argc) kname   = argv[++i];
        else if (strcmp(argv[i], "-K") == 0 && i+1 < argc) ksize   = atoi(argv[++i]);
        else if (strcmp(argv[i], "-n") == 0 && i+1 < argc) repeat  = atoi(argv[++i]);
        else if (strcmp(argv[i], "-w") == 0 && i+1 < argc) warmup  = atoi(argv[++i]);
        else if (strcmp(argv[i], "-r") == 0 && i+1 < argc) runs    = atoi(argv[++i]);
        else if (strcmp(argv[i], "-j") == 0 && i+1 < argc) max_w     = atoi(argv[++i]);
        else if (strcmp(argv[i], "-W") == 0 && i+1 < argc) { int v = atoi(argv[++i]); min_w = max_w = v; }
        else if (strcmp(argv[i], "-J") == 0 && i+1 < argc) n_writers = atoi(argv[++i]);
        else if (strcmp(argv[i], "-Q") == 0 && i+1 < argc) queue_cap = atoi(argv[++i]);
        else if (strcmp(argv[i], "-L") == 0 && i+1 < argc) label     = argv[++i];
        else usage(argv[0]);
    }
    if (!in_dir || !out_dir) usage(argv[0]);

    int    generated = 0;
    Kernel kernel;
    if (ksize > 0) {
        if (ksize % 2 == 0) { fprintf(stderr, "kernel size must be odd\n"); return 1; }
        kernel    = make_gaussian(ksize);
        generated = 1;
    } else {
        kernel = kernel_by_name(kname);
        if (!kernel.data) { fprintf(stderr, "unknown kernel: %s\n", kname); return 1; }
    }

    char **base_in, **base_out;
    int    base_n = collect_images(in_dir, &base_in, &base_out, out_dir);
    if (base_n <= 0) { fprintf(stderr, "no images in %s\n", in_dir); return 1; }

    char **in_paths, **out_paths;
    int    n;
    build_paths(base_in, base_out, base_n, repeat, &in_paths, &out_paths, &n);

    fprintf(stderr, "[%s] %d image(s) × %d repeat = %d per run | kernel: %s | warmup=%d runs=%d\n",
            label, base_n, repeat, n,
            ksize > 0 ? "gaussian(generated)" : kname,
            warmup, runs);

    printf("label,config,mean_ms,speedup\n");

    fprintf(stderr, "  naive...\n");
    double naive_ms = bench_naive(in_paths, out_paths, n, &kernel, PAD_REPLICATE, warmup, runs);
    printf("%s,naive,%.3f,1.000\n", label, naive_ms);
    fprintf(stderr, "  naive: %.1f ms\n", naive_ms);

    for (int w = min_w; w <= max_w; w *= 2) {
        int   auto_nw = w / 4 > 2 ? w / 4 : 2;     /* max(2, w/4) */
        int   nw      = n_writers > 0 ? n_writers : auto_nw;
        char  cfg[32];
        snprintf(cfg, sizeof(cfg), "pipeline_w%d", w);
        fprintf(stderr, "  %s (writers=%d)...\n", cfg, nw);
        double ms = bench_pipeline(in_paths, out_paths, n, &kernel, PAD_REPLICATE,
                                   w, nw, queue_cap, warmup, runs);
        printf("%s,%s,%.3f,%.4f\n", label, cfg, ms, naive_ms / ms);
        fprintf(stderr, "  %s: %.1f ms (speedup %.2fx)\n", cfg, ms, naive_ms / ms);
    }

    for (int i = 0; i < base_n; i++) { free(base_in[i]); free(base_out[i]); }
    free(base_in); free(base_out); free(in_paths); free(out_paths);
    if (generated) free(kernel.data);
    return 0;
}
