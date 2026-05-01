#include <stdlib.h>
#include <stdio.h>
#include <omp.h>
#include "convolution.h"

static int clamp_par(int val, int min, int max)
{
    if (val < min) return min;
    if (val > max) return max;
    return val;
}

static int reflect_par(int val, int size)
{
    if (val < 0) return -val;
    if (val >= size) return 2 * size - val - 2;
    return val;
}

static float sample_flt(const FloatImage *src, int x, int y, PadMode pad)
{
    switch (pad) {
    case PAD_ZERO:
        if (x < 0 || x >= src->width || y < 0 || y >= src->height) return 0.0f;
        return src->data[y * src->width + x];
    case PAD_REPLICATE:
        x = clamp_par(x, 0, src->width - 1);
        y = clamp_par(y, 0, src->height - 1);
        return src->data[y * src->width + x];
    case PAD_REFLECT:
        x = reflect_par(x, src->width);
        y = reflect_par(y, src->height);
        return src->data[y * src->width + x];
    }
    return 0.0f;
}

static float compute_pixel_flt(const FloatImage *src, const Kernel *kernel, int px, int py,
                               int half, PadMode pad)
{
    float sum = 0.0f;
    for (int ky = 0; ky < kernel->size; ky++)
        for (int kx = 0; kx < kernel->size; kx++)
            sum += kernel->data[ky * kernel->size + kx] *
                   sample_flt(src, px + kx - half, py + ky - half, pad);
    return sum;
}

FloatImage convolve_float_par(const FloatImage *src, const Kernel *kernel, PadMode pad,
                              int num_threads, ParMode par, int tile_h, int tile_w)
{
    FloatImage dst = {NULL, src->width, src->height};
    dst.data       = malloc(dst.width * dst.height * sizeof(float));
    if (dst.data == NULL) {
        fprintf(stderr, "convolve_float_par: out of memory\n");
        return dst;
    }

    int W    = src->width;
    int H    = src->height;
    int half = kernel->size / 2;

    switch (par) {
    case PAR_ROW:
#pragma omp parallel for num_threads(num_threads) schedule(static)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                dst.data[y * W + x] = compute_pixel_flt(src, kernel, x, y, half, pad);
        break;

    case PAR_COL:
#pragma omp parallel for num_threads(num_threads) schedule(static)
        for (int x = 0; x < W; x++)
            for (int y = 0; y < H; y++)
                dst.data[y * W + x] = compute_pixel_flt(src, kernel, x, y, half, pad);
        break;

    case PAR_PIXEL:
#pragma omp parallel for collapse(2) num_threads(num_threads) schedule(static)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                dst.data[y * W + x] = compute_pixel_flt(src, kernel, x, y, half, pad);
        break;

    case PAR_TILE: {
        int th       = tile_h > 0 ? tile_h : H;
        int tw       = tile_w > 0 ? tile_w : W;
        int ntiles_y = (H + th - 1) / th;
        int ntiles_x = (W + tw - 1) / tw;
        int ntiles   = ntiles_y * ntiles_x;

#pragma omp parallel for num_threads(num_threads) schedule(static)
        for (int t = 0; t < ntiles; t++) {
            int ty = t / ntiles_x, tx = t % ntiles_x;
            int y0 = ty * th, y1 = y0 + th < H ? y0 + th : H;
            int x0 = tx * tw, x1 = x0 + tw < W ? x0 + tw : W;
            for (int y = y0; y < y1; y++)
                for (int x = x0; x < x1; x++)
                    dst.data[y * W + x] = compute_pixel_flt(src, kernel, x, y, half, pad);
        }
        break;
    }
    }

    return dst;
}

GrayImage convolve_gray_par(const GrayImage *src, const Kernel *kernel, PadMode pad,
                            int num_threads, ParMode par, int tile_h, int tile_w)
{
    FloatImage fsrc = image_to_float(src);
    FloatImage fdst = convolve_float_par(&fsrc, kernel, pad, num_threads, par, tile_h, tile_w);
    GrayImage  dst  = image_to_gray(&fdst);
    image_float_free(&fsrc);
    image_float_free(&fdst);
    return dst;
}

ColorImage convolve_color_par(const ColorImage *src, const Kernel *kernel, PadMode pad,
                              int num_threads, ParMode par, int tile_h, int tile_w)
{
    FloatImage r, g, b;
    image_color_split(src, &r, &g, &b);

    FloatImage dr = convolve_float_par(&r, kernel, pad, num_threads, par, tile_h, tile_w);
    FloatImage dg = convolve_float_par(&g, kernel, pad, num_threads, par, tile_h, tile_w);
    FloatImage db = convolve_float_par(&b, kernel, pad, num_threads, par, tile_h, tile_w);

    image_float_free(&r);
    image_float_free(&g);
    image_float_free(&b);

    ColorImage dst = image_color_merge(&dr, &dg, &db);
    image_float_free(&dr);
    image_float_free(&dg);
    image_float_free(&db);
    return dst;
}
