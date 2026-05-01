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
    if (val < 0)    return -val;
    if (val >= size) return 2 * size - val - 2;
    return val;
}

static unsigned char sample(const GrayImage *src, int x, int y, PadMode pad)
{
    switch (pad) {
        case PAD_ZERO:
            if (x < 0 || x >= src->width || y < 0 || y >= src->height)
                return 0;
            return src->data[y * src->width + x];

        case PAD_REPLICATE:
            x = clamp(x, 0, src->width  - 1);
            y = clamp(y, 0, src->height - 1);
            return src->data[y * src->width + x];

        case PAD_REFLECT:
            x = reflect(x, src->width);
            y = reflect(y, src->height);
            return src->data[y * src->width + x];
    }
    return 0;
}

static unsigned char compute_pixel(const GrayImage *src, const Kernel *kernel,
                                   int px, int py, PadMode pad)
{
    int half = kernel->size / 2;
    float sum = 0.0f;

    for (int ky = 0; ky < kernel->size; ky++) {
        for (int kx = 0; kx < kernel->size; kx++) {
            float k = kernel->data[ky * kernel->size + kx];
            float p = sample(src, px + kx - half, py + ky - half, pad);
            sum += k * p;
        }
    }

    if (sum < 0.0f)   sum = 0.0f;
    if (sum > 255.0f) sum = 255.0f;
    return (unsigned char)sum;
}

static float sample_float(const FloatImage *src, int x, int y, PadMode pad)
{
    switch (pad) {
        case PAD_ZERO:
            if (x < 0 || x >= src->width || y < 0 || y >= src->height)
                return 0.0f;
            return src->data[y * src->width + x];
        case PAD_REPLICATE:
            x = clamp(x, 0, src->width  - 1);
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
    FloatImage dst = { NULL, src->width, src->height };
    dst.data = malloc(dst.width * dst.height * sizeof(float));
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
                    sum += kernel->data[ky * kernel->size + kx]
                         * sample_float(src, x + kx - half, y + ky - half, pad);
            dst.data[y * dst.width + x] = sum;
        }
    }
    return dst;
}

GrayImage convolve_gray(const GrayImage *src, const Kernel *kernel, PadMode pad)
{
    GrayImage dst = {NULL, src->width, src->height};
    dst.data = malloc(dst.width * dst.height * sizeof(unsigned char));
    if (dst.data == NULL) {
        fprintf(stderr, "convolve_gray: out of memory\n");
        return dst;
    }

    for (int y = 0; y < src->height; y++) {
        for (int x = 0; x < src->width; x++) {
            dst.data[y * dst.width + x] = compute_pixel(src, kernel, x, y, pad);
        }
    }

    return dst;
}
