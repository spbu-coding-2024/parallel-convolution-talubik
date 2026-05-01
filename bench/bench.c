#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "convolution/convolution.h"
#include "filters/kernels.h"
#include "image/image.h"

#define WARMUP 2

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static double mean(double *arr, int n)
{
    double s = 0.0;
    for (int i = 0; i < n; i++) s += arr[i];
    return s / n;
}

static void usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s -i IMAGE [-j MAX_THREADS] [-r RUNS]\n"
            "  -i IMAGE       input image (gray or color)\n"
            "  -j MAX_THREADS max thread count to test (default: 8)\n"
            "  -r RUNS        timed runs per config, mean reported (default: 100)\n",
            prog);
    exit(1);
}

int main(int argc, char **argv)
{
    const char *path        = NULL;
    int         max_threads = 8;
    int         runs        = 100;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-i") == 0 && i + 1 < argc)
            path = argv[++i];
        else if (strcmp(argv[i], "-j") == 0 && i + 1 < argc)
            max_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "-r") == 0 && i + 1 < argc)
            runs = atoi(argv[++i]);
        else
            usage(argv[0]);
    }
    if (!path) usage(argv[0]);

    int channels = image_channels(path);
    if (channels <= 0) {
        fprintf(stderr, "Cannot read image: %s\n", path);
        return 1;
    }

    FloatImage img;
    if (channels >= 3) {
        ColorImage c = image_load_color(path);
        FloatImage r, g, b;
        image_color_split(&c, &r, &g, &b);
        img = r;
        image_float_free(&g);
        image_float_free(&b);
        image_color_free(&c);
    } else {
        GrayImage gray = image_load_gray(path);
        img            = image_to_float(&gray);
        image_free(&gray);
    }

    Kernel kernel = KERNEL_GAUSSIAN_BLUR;

    const char *par_names[] = {"ROW", "COL", "PIXEL", "TILE"};
    ParMode     par_modes[] = {PAR_ROW, PAR_COL, PAR_PIXEL, PAR_TILE};

    double *samples = malloc(runs * sizeof(double));

    printf("image: %dx%d  kernel: gaussian_blur 3x3  warmup=%d  runs=%d\n",
           img.width, img.height, WARMUP, runs);
    printf("%-8s  %-8s  %-10s  %s\n", "mode", "threads", "mean_ms", "speedup");
    printf("%-8s  %-8s  %-10s  %s\n", "--------", "--------", "----------", "-------");

    /* sequential baseline */
    for (int r = 0; r < WARMUP; r++) {
        FloatImage dst = convolve_float(&img, &kernel, PAD_REPLICATE);
        image_float_free(&dst);
    }
    for (int r = 0; r < runs; r++) {
        double     t0  = now_sec();
        FloatImage dst = convolve_float(&img, &kernel, PAD_REPLICATE);
        samples[r]     = (now_sec() - t0) * 1000.0;
        image_float_free(&dst);
    }
    double seq_ms = mean(samples, runs);
    printf("%-8s  %-8s  %-10.2f  %.2f\n", "seq", "-", seq_ms, 1.0);

    /* parallel variants */
    for (int mi = 0; mi < 4; mi++) {
        for (int t = 1; t <= max_threads; t *= 2) {
            for (int r = 0; r < WARMUP; r++) {
                FloatImage dst = convolve_float_par(&img, &kernel, PAD_REPLICATE, t,
                                                    par_modes[mi], 64, 64);
                image_float_free(&dst);
            }
            for (int r = 0; r < runs; r++) {
                double     t0  = now_sec();
                FloatImage dst = convolve_float_par(&img, &kernel, PAD_REPLICATE, t,
                                                    par_modes[mi], 64, 64);
                samples[r]     = (now_sec() - t0) * 1000.0;
                image_float_free(&dst);
            }
            double mn = mean(samples, runs);
            printf("%-8s  %-8d  %-10.2f  %.2f\n",
                   par_names[mi], t, mn, seq_ms / mn);
        }
    }

    free(samples);
    image_float_free(&img);
    return 0;
}
