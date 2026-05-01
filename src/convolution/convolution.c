#include <stdlib.h>
#include <stdio.h>
#include "convolution.h"

static int clamp(int val, int min, int max)
{
    if (val < min) return min;
    if (val > max) return max;
    return val;
}

static int reflect(int val, int size)
{
    if (val < 0) return -val;
    if (val >= size) return 2 * size - val - 2;
    return val;
}

static float sample_float(const FloatImage *src, int x, int y, PadMode pad)
{
    switch (pad) {
    case PAD_ZERO:
        if (x < 0 || x >= src->width || y < 0 || y >= src->height) return 0.0f;
        return src->data[y * src->width + x];
    case PAD_REPLICATE:
        x = clamp(x, 0, src->width - 1);
        y = clamp(y, 0, src->height - 1);
        return src->data[y * src->width + x];
    case PAD_REFLECT:
        x = reflect(x, src->width);
        y = reflect(y, src->height);
        return src->data[y * src->width + x];
    }
    return 0.0f;
}

FloatImage convolve_float(const FloatImage *src, const Kernel *kernel, PadMode pad)
{
    FloatImage dst = {NULL, src->width, src->height};
    dst.data       = malloc(dst.width * dst.height * sizeof(float));
    if (dst.data == NULL) {
        fprintf(stderr, "convolve_float: out of memory\n");
        return dst;
    }

    int half = kernel->size / 2;
    for (int y = 0; y < src->height; y++) {
        for (int x = 0; x < src->width; x++) {
            float sum = 0.0f;
            for (int ky = 0; ky < kernel->size; ky++)
                for (int kx = 0; kx < kernel->size; kx++)
                    sum += kernel->data[ky * kernel->size + kx] *
                           sample_float(src, x + kx - half, y + ky - half, pad);
            dst.data[y * dst.width + x] = sum;
        }
    }
    return dst;
}

GrayImage convolve_gray(const GrayImage *src, const Kernel *kernel, PadMode pad)
{
    FloatImage fsrc = image_to_float(src);
    FloatImage fdst = convolve_float(&fsrc, kernel, pad);
    GrayImage  dst  = image_to_gray(&fdst);
    image_float_free(&fsrc);
    image_float_free(&fdst);
    return dst;
}

ColorImage convolve_color(const ColorImage *src, const Kernel *kernel, PadMode pad)
{
    FloatImage r, g, b;
    image_color_split(src, &r, &g, &b);

    FloatImage dr = convolve_float(&r, kernel, pad);
    FloatImage dg = convolve_float(&g, kernel, pad);
    FloatImage db = convolve_float(&b, kernel, pad);

    image_float_free(&r);
    image_float_free(&g);
    image_float_free(&b);

    ColorImage dst = image_color_merge(&dr, &dg, &db);
    image_float_free(&dr);
    image_float_free(&dg);
    image_float_free(&db);
    return dst;
}
