#ifndef CONVOLUTION_GPU_H
#define CONVOLUTION_GPU_H

#include "convolution/convolution.h"
#include "gpu/gpu_ctx.h"

FloatImage convolve_float_gpu(const FloatImage *src, const Kernel *kernel, PadMode pad);
ColorImage convolve_color_gpu(const ColorImage *src, const Kernel *kernel, PadMode pad);

typedef struct GpuExec GpuExec;

GpuExec *gpu_exec_create(void);
void     gpu_exec_destroy(GpuExec *exec);

typedef enum {
    GPU_KERNEL_AUTO = 0,
    GPU_KERNEL_NAIVE,
    GPU_KERNEL_TILED,
} GpuKernelMode;

FloatImage convolve_float_gpu_exec(const FloatImage *src, const Kernel *kernel, PadMode pad,
                                    GpuExec *exec);
ColorImage convolve_color_gpu_exec(const ColorImage *src, const Kernel *kernel, PadMode pad,
                                    GpuExec *exec);

FloatImage convolve_float_gpu_exec_mode(const FloatImage *src, const Kernel *kernel, PadMode pad,
                                        GpuExec *exec, GpuKernelMode mode);

#endif
