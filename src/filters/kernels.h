#ifndef KERNELS_H
#define KERNELS_H

#include <string.h>
#include "../convolution/convolution.h"

static float KERNEL_BOX_BLUR_DATA[] = {1 / 9.0f, 1 / 9.0f, 1 / 9.0f, 1 / 9.0f, 1 / 9.0f,
                                       1 / 9.0f, 1 / 9.0f, 1 / 9.0f, 1 / 9.0f};

static float KERNEL_GAUSSIAN_BLUR_DATA[] = {1 / 16.0f, 2 / 16.0f, 1 / 16.0f, 2 / 16.0f, 4 / 16.0f,
                                            2 / 16.0f, 1 / 16.0f, 2 / 16.0f, 1 / 16.0f};

static float KERNEL_SHARPEN_DATA[] = {0.0f, -1.0f, 0.0f, -1.0f, 5.0f, -1.0f, 0.0f, -1.0f, 0.0f};

static float KERNEL_EDGE_DATA[] = {-1.0f, -1.0f, -1.0f, -1.0f, 8.0f, -1.0f, -1.0f, -1.0f, -1.0f};

static float KERNEL_EMBOSS_DATA[] = {-2.0f, -1.0f, 0.0f, -1.0f, 1.0f, 1.0f, 0.0f, 1.0f, 2.0f};

static Kernel KERNEL_BOX_BLUR      = {KERNEL_BOX_BLUR_DATA, 3};
static Kernel KERNEL_GAUSSIAN_BLUR = {KERNEL_GAUSSIAN_BLUR_DATA, 3};
static Kernel KERNEL_SHARPEN       = {KERNEL_SHARPEN_DATA, 3};
static Kernel KERNEL_EDGE          = {KERNEL_EDGE_DATA, 3};
static Kernel KERNEL_EMBOSS        = {KERNEL_EMBOSS_DATA, 3};

static Kernel kernel_by_name(const char *name)
{
    if (strcmp(name, "box_blur") == 0) return KERNEL_BOX_BLUR;
    if (strcmp(name, "gaussian_blur") == 0) return KERNEL_GAUSSIAN_BLUR;
    if (strcmp(name, "sharpen") == 0) return KERNEL_SHARPEN;
    if (strcmp(name, "edge") == 0) return KERNEL_EDGE;
    if (strcmp(name, "emboss") == 0) return KERNEL_EMBOSS;

    Kernel empty = {NULL, 0};
    return empty;
}

#endif
