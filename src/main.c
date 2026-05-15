#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>

#include "image/image.h"
#include "convolution/convolution.h"
#include "filters/kernels.h"
#include "pipeline/pipeline.h"
#ifdef HAVE_OPENCL
#include "gpu/convolution_gpu.h"
#include "gpu/gpu_ctx.h"
#endif

static void usage(const char *prog)
{
    fprintf(
        stderr,
        "Single image:\n"
        "  %s -i INPUT -o OUTPUT -k KERNEL [-p PAD] [-j THREADS] [-m MODE] [-T TH,TW] [-s N] [-g]\n"
        "\n"
        "Batch (pipeline):\n"
        "  %s -B INPUT_DIR -O OUTPUT_DIR -k KERNEL [-p PAD]\n"
        "         [-j THREADS] [-m MODE] [-T TH,TW]\n"
        "         [-W WORKERS] [-G GPU_WORKERS] [-J WRITERS] [-Q QUEUE_CAP]\n"
        "\n"
        "  -k KERNEL   box_blur, gaussian_blur, sharpen, edge, emboss\n"
        "  -p PAD      zero, replicate (default), reflect\n"
        "  -j THREADS  threads per worker (default: 1)\n"
        "  -m MODE     row (default), col, pixel, tile\n"
        "  -T TH,TW    tile size (default: 32,32)\n"
        "  -s N        repeat filter N times, single mode only (default: 1)\n"
        "  -g          run on GPU (OpenCL), single mode only\n"
        "  -W N        number of CPU worker threads in pipeline (default: 4)\n"
        "  -G N        number of GPU (OpenCL) worker threads in pipeline (default: 0)\n"
        "  -J N        number of writer threads in pipeline (default: 1)\n"
        "  -Q N        queue capacity in pipeline (default: 8)\n",
        prog, prog);
}

static PadMode parse_pad(const char *s)
{
    if (strcmp(s, "zero") == 0) return PAD_ZERO;
    if (strcmp(s, "reflect") == 0) return PAD_REFLECT;
    return PAD_REPLICATE;
}

static ParMode parse_par(const char *s)
{
    if (strcmp(s, "col") == 0) return PAR_COL;
    if (strcmp(s, "pixel") == 0) return PAR_PIXEL;
    if (strcmp(s, "tile") == 0) return PAR_TILE;
    return PAR_ROW;
}

static int collect_images(const char *dir, char ***out_paths)
{
    DIR *d = opendir(dir);
    if (!d) {
        perror(dir);
        return -1;
    }

    int    cap   = 64;
    int    count = 0;
    char **paths = malloc(cap * sizeof(char *));

    struct dirent *e;
    while ((e = readdir(d))) {
        const char *name = e->d_name;
        int         n    = strlen(name);
        if (n < 4) continue;
        const char *ext = name + n - 4;
        if (strcmp(ext, ".jpg") != 0 && strcmp(ext, ".png") != 0 && strcmp(ext, ".bmp") != 0 &&
            strcmp(name + n - 5, ".jpeg") != 0)
            continue;

        if (count == cap) {
            cap *= 2;
            paths = realloc(paths, cap * sizeof(char *));
        }
        /* dir + "/" + name */
        int   len      = strlen(dir) + 1 + n + 1;
        char *fullpath = malloc(len);
        snprintf(fullpath, len, "%s/%s", dir, name);
        paths[count++] = fullpath;
    }
    closedir(d);
    *out_paths = paths;
    return count;
}

static char *make_out_path(const char *out_dir, const char *in_path)
{
    const char *base = strrchr(in_path, '/');
    base             = base ? base + 1 : in_path;
    int   len        = strlen(out_dir) + 1 + strlen(base) + 1;
    char *p          = malloc(len);
    snprintf(p, len, "%s/%s", out_dir, base);
    return p;
}

/* ------------------------------------------------------------------ batch */
static int run_batch(const char *in_dir, const char *out_dir, const Kernel *kernel, PadMode pad,
                     int threads, ParMode par, int tile_h, int tile_w, int n_workers,
                     int n_gpu_workers, int n_writers, int queue_cap)
{
    char **in_paths;
    int    n = collect_images(in_dir, &in_paths);
    if (n <= 0) {
        fprintf(stderr, "no images in %s\n", in_dir);
        return 1;
    }

    char **out_paths = malloc(n * sizeof(char *));
    for (int i = 0; i < n; i++)
        out_paths[i] = make_out_path(out_dir, in_paths[i]);

    printf("batch: %d images, %d cpu_workers, %d gpu_workers, %d writers, "
           "queue=%d, threads_per_worker=%d\n",
           n, n_workers, n_gpu_workers, n_writers, queue_cap, threads);

    PipelineConfig cfg = {
        .in_paths           = in_paths,
        .out_paths          = out_paths,
        .n_images           = n,
        .kernel             = kernel,
        .pad                = pad,
        .n_workers          = n_workers,
        .n_gpu_workers      = n_gpu_workers,
        .n_writers          = n_writers,
        .threads_per_worker = threads,
        .par_mode           = par,
        .tile_h             = tile_h,
        .tile_w             = tile_w,
        .queue_capacity     = queue_cap,
    };
    pipeline_run(&cfg);

    for (int i = 0; i < n; i++) {
        free(in_paths[i]);
        free(out_paths[i]);
    }
    free(in_paths);
    free(out_paths);
    return 0;
}

/* ------------------------------------------------------------------ main */
int main(int argc, char *argv[])
{
    const char *input         = NULL;
    const char *output        = NULL;
    const char *in_dir        = NULL;
    const char *out_dir       = NULL;
    const char *kname         = NULL;
    const char *pname         = "replicate";
    const char *mname         = "row";
    int         threads       = 1;
    int         tile_h        = 32;
    int         tile_w        = 32;
    int         repeat        = 1;
    int         n_workers     = 4;
    int         n_gpu_workers = 0;
    int         n_writers     = 1;
    int         queue_cap     = 8;
    int         use_gpu       = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-i") == 0 && i + 1 < argc)
            input = argv[++i];
        else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc)
            output = argv[++i];
        else if (strcmp(argv[i], "-B") == 0 && i + 1 < argc)
            in_dir = argv[++i];
        else if (strcmp(argv[i], "-O") == 0 && i + 1 < argc)
            out_dir = argv[++i];
        else if (strcmp(argv[i], "-k") == 0 && i + 1 < argc)
            kname = argv[++i];
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc)
            pname = argv[++i];
        else if (strcmp(argv[i], "-m") == 0 && i + 1 < argc)
            mname = argv[++i];
        else if (strcmp(argv[i], "-j") == 0 && i + 1 < argc)
            threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "-s") == 0 && i + 1 < argc)
            repeat = atoi(argv[++i]);
        else if (strcmp(argv[i], "-g") == 0)
            use_gpu = 1;
        else if (strcmp(argv[i], "-W") == 0 && i + 1 < argc)
            n_workers = atoi(argv[++i]);
        else if (strcmp(argv[i], "-G") == 0 && i + 1 < argc)
            n_gpu_workers = atoi(argv[++i]);
        else if (strcmp(argv[i], "-J") == 0 && i + 1 < argc)
            n_writers = atoi(argv[++i]);
        else if (strcmp(argv[i], "-Q") == 0 && i + 1 < argc)
            queue_cap = atoi(argv[++i]);
        else if (strcmp(argv[i], "-T") == 0 && i + 1 < argc)
            sscanf(argv[++i], "%d,%d", &tile_h, &tile_w);
        else {
            usage(argv[0]);
            return 1;
        }
    }

    if (!kname) {
        usage(argv[0]);
        return 1;
    }
    if (n_workers < 0) {
        fprintf(stderr, "-W: must be >= 0\n");
        return 1;
    }
    if (n_gpu_workers < 0) {
        fprintf(stderr, "-G: must be >= 0\n");
        return 1;
    }
    if (n_workers + n_gpu_workers < 1) {
        fprintf(stderr, "-W + -G: need at least one worker\n");
        return 1;
    }
    if (n_writers < 1) {
        fprintf(stderr, "-J: writers must be >= 1\n");
        return 1;
    }
    if (queue_cap < 1) {
        fprintf(stderr, "-Q: queue capacity must be >= 1\n");
        return 1;
    }

    Kernel kernel = kernel_by_name(kname);
    if (kernel.data == NULL) {
        fprintf(stderr, "unknown kernel: %s\n", kname);
        return 1;
    }

    PadMode pad = parse_pad(pname);
    ParMode par = parse_par(mname);

    if (in_dir && out_dir)
        return run_batch(in_dir, out_dir, &kernel, pad, threads, par, tile_h, tile_w, n_workers,
                         n_gpu_workers, n_writers, queue_cap);

    if (!input || !output) {
        usage(argv[0]);
        return 1;
    }
    if (repeat < 1) repeat = 1;

    int color = image_channels(input) >= 3;

#ifndef HAVE_OPENCL
    if (use_gpu) {
        fprintf(stderr, "-g: built without OpenCL support\n");
        return 1;
    }
#endif

    if (use_gpu)
        printf("mode:    GPU (OpenCL), repeat=%d, channels=%s\n", repeat, color ? "RGB" : "gray");
    else if (threads == 1)
        printf("mode:    sequential, repeat=%d, channels=%s\n", repeat, color ? "RGB" : "gray");
    else if (par == PAR_TILE)
        printf("mode:    parallel (%d threads, tile %dx%d), repeat=%d, channels=%s\n", threads,
               tile_h, tile_w, repeat, color ? "RGB" : "gray");
    else
        printf("mode:    parallel (%d threads, %s), repeat=%d, channels=%s\n", threads, mname,
               repeat, color ? "RGB" : "gray");

#ifdef HAVE_OPENCL
    GpuExec *exec = NULL;
    if (use_gpu) {
        exec = gpu_exec_create();
        if (!exec) {
            fprintf(stderr, "gpu_exec_create failed\n");
            return 1;
        }
    }
#endif

    if (color) {
        ColorImage src = image_load_color(input);
        if (!src.data) return 1;
        printf("loaded:  %s (%dx%d)\n", input, src.width, src.height);

        for (int i = 0; i < repeat; i++) {
            ColorImage next;
#ifdef HAVE_OPENCL
            if (use_gpu)
                next = convolve_color_gpu_exec(&src, &kernel, pad, exec);
            else
#endif
                if (threads == 1)
                next = convolve_color(&src, &kernel, pad);
            else
                next = convolve_color_par(&src, &kernel, pad, threads, par, tile_h, tile_w);
            image_color_free(&src);
            src = next;
        }

        if (!src.data) return 1;
        if (image_save_color(output, &src) != 0) {
            image_color_free(&src);
            return 1;
        }
        image_color_free(&src);
    } else {
        GrayImage gray = image_load_gray(input);
        if (!gray.data) return 1;
        printf("loaded:  %s (%dx%d)\n", input, gray.width, gray.height);

        FloatImage cur = image_to_float(&gray);
        image_free(&gray);

        for (int i = 0; i < repeat; i++) {
            FloatImage next;
#ifdef HAVE_OPENCL
            if (use_gpu)
                next = convolve_float_gpu_exec(&cur, &kernel, pad, exec);
            else
#endif
                if (threads == 1)
                next = convolve_float(&cur, &kernel, pad);
            else
                next = convolve_float_par(&cur, &kernel, pad, threads, par, tile_h, tile_w);
            image_float_free(&cur);
            cur = next;
        }

        GrayImage dst = image_to_gray(&cur);
        image_float_free(&cur);
        if (!dst.data) return 1;
        if (image_save_gray(output, &dst) != 0) {
            image_free(&dst);
            return 1;
        }
        image_free(&dst);
    }

#ifdef HAVE_OPENCL
    if (exec) gpu_exec_destroy(exec);
    if (use_gpu) gpu_shutdown();
#endif

    printf("saved:   %s\n", output);
    return 0;
}
