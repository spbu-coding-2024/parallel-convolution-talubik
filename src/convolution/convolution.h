#ifndef CONVOLUTION_H
#define CONVOLUTION_H

#include "../image/image.h"

typedef struct {
    float *data;
    int    size;
} Kernel;

typedef enum {
    PAD_ZERO,
    PAD_REPLICATE,
    PAD_REFLECT
} PadMode;

GrayImage  convolve_gray(const GrayImage *src, const Kernel *kernel, PadMode pad);

/* Свёртка без clamping — для композициональности */
FloatImage convolve_float(const FloatImage *src, const Kernel *kernel, PadMode pad);

#endif
