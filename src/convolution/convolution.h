#ifndef CONVOLUTION_H
#define CONVOLUTION_H

#include "../image/image.h"

typedef struct {
    float *data;
    int    size;
} Kernel;

typedef enum { PAD_ZERO, PAD_REPLICATE, PAD_REFLECT } PadMode;

typedef enum { PAR_ROW, PAR_COL, PAR_PIXEL, PAR_TILE } ParMode;

/* последовательные */
GrayImage  convolve_gray(const GrayImage *src, const Kernel *kernel, PadMode pad);
FloatImage convolve_float(const FloatImage *src, const Kernel *kernel, PadMode pad);
ColorImage convolve_color(const ColorImage *src, const Kernel *kernel, PadMode pad);

GrayImage  convolve_gray_par(const GrayImage *src, const Kernel *kernel, PadMode pad,
                             int num_threads, ParMode par, int tile_h, int tile_w);
FloatImage convolve_float_par(const FloatImage *src, const Kernel *kernel, PadMode pad,
                              int num_threads, ParMode par, int tile_h, int tile_w);
ColorImage convolve_color_par(const ColorImage *src, const Kernel *kernel, PadMode pad,
                              int num_threads, ParMode par, int tile_h, int tile_w);

#endif
