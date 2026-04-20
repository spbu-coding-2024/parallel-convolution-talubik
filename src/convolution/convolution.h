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

typedef enum {
    PAR_ROW,    /* одна строка на поток (row-major, cache-friendly) */
    PAR_COL,    /* один столбец на поток                           */
    PAR_PIXEL,  /* один пиксель на поток, collapse(2)              */
    PAR_TILE    /* прямоугольная решётка тайлов                    */
} ParMode;

/* последовательные */
GrayImage  convolve_gray(const GrayImage *src, const Kernel *kernel, PadMode pad);
FloatImage convolve_float(const FloatImage *src, const Kernel *kernel, PadMode pad);

/* параллельные.
   PAR_TILE: tile_h и tile_w задают размер тайла (> 0).
   Остальные режимы: tile_h, tile_w игнорируются (передавайте 0). */
GrayImage  convolve_gray_par(const GrayImage *src, const Kernel *kernel, PadMode pad,
                              int num_threads, ParMode par, int tile_h, int tile_w);
FloatImage convolve_float_par(const FloatImage *src, const Kernel *kernel, PadMode pad,
                               int num_threads, ParMode par, int tile_h, int tile_w);

#endif
