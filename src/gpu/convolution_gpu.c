#include "convolution_gpu.h"
#include "gpu_ctx.h"
#include "image/image.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PAD_ZERO_VAL 0
#define PAD_REPLICATE_VAL 1
#define PAD_REFLECT_VAL 2

#define TILE 8
#define TILED_KSIZE_MIN 5

struct GpuExec {
    cl_command_queue queue;
    cl_kernel        kern_naive;
    cl_kernel        kern_tiled;

    cl_mem buf_src;
    size_t buf_src_cap;
    cl_mem buf_dst;
    size_t buf_dst_cap;
    cl_mem buf_kern;
    size_t buf_kern_cap;
};

static int pad_to_int(PadMode p)
{
    switch (p) {
    case PAD_ZERO:
        return PAD_ZERO_VAL;
    case PAD_REPLICATE:
        return PAD_REPLICATE_VAL;
    case PAD_REFLECT:
        return PAD_REFLECT_VAL;
    }
    return PAD_REPLICATE_VAL;
}

static size_t round_up(size_t v, size_t multiple)
{
    return ((v + multiple - 1) / multiple) * multiple;
}

static cl_mem ensure_buf(cl_context ctx, cl_mem *buf, size_t *cap, size_t needed)
{
    if (*buf && *cap >= needed) return *buf;
    if (*buf) {
        clReleaseMemObject(*buf);
        *buf = NULL;
        *cap = 0;
    }
    cl_int err;
    *buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, needed, NULL, &err);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "ensure_buf: %s\n", gpu_error_string(err));
        *buf = NULL;
        return NULL;
    }
    *cap = needed;
    return *buf;
}

GpuExec *gpu_exec_create(void)
{
    if (gpu_init() != 0) return NULL;

    GpuExec *exec = calloc(1, sizeof *exec);
    if (!exec) return NULL;

    cl_int     err;
    cl_context ctx  = gpu_context();
    cl_program prog = gpu_program();

    exec->queue = clCreateCommandQueue(ctx, gpu_device(), 0, &err);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "exec queue: %s\n", gpu_error_string(err));
        goto fail;
    }

    exec->kern_naive = clCreateKernel(prog, "convolve_naive", &err);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "kern_naive: %s\n", gpu_error_string(err));
        goto fail;
    }

    exec->kern_tiled = clCreateKernel(prog, "convolve_tiled", &err);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "kern_tiled: %s\n", gpu_error_string(err));
        goto fail;
    }

    return exec;

fail:
    gpu_exec_destroy(exec);
    return NULL;
}

void gpu_exec_destroy(GpuExec *exec)
{
    if (!exec) return;
    if (exec->buf_src) clReleaseMemObject(exec->buf_src);
    if (exec->buf_dst) clReleaseMemObject(exec->buf_dst);
    if (exec->buf_kern) clReleaseMemObject(exec->buf_kern);
    if (exec->kern_naive) clReleaseKernel(exec->kern_naive);
    if (exec->kern_tiled) clReleaseKernel(exec->kern_tiled);
    if (exec->queue) clReleaseCommandQueue(exec->queue);
    free(exec);
}

FloatImage convolve_float_gpu_exec_mode(const FloatImage *src, const Kernel *kernel, PadMode pad,
                                        GpuExec *exec, GpuKernelMode mode)
{
    FloatImage dst = {NULL, src->width, src->height};
    if (!exec) {
        fprintf(stderr, "convolve_float_gpu_exec: NULL exec\n");
        return dst;
    }

    cl_context ctx        = gpu_context();
    int        w          = src->width;
    int        h          = src->height;
    int        ksize      = kernel->size;
    int        pad_int    = pad_to_int(pad);
    size_t     img_bytes  = (size_t)w * h * sizeof(float);
    size_t     kern_bytes = (size_t)ksize * ksize * sizeof(float);

    if (!ensure_buf(ctx, &exec->buf_src, &exec->buf_src_cap, img_bytes)) return dst;
    if (!ensure_buf(ctx, &exec->buf_dst, &exec->buf_dst_cap, img_bytes)) return dst;
    if (!ensure_buf(ctx, &exec->buf_kern, &exec->buf_kern_cap, kern_bytes)) return dst;

    cl_int err;
    err = clEnqueueWriteBuffer(exec->queue, exec->buf_src, CL_FALSE, 0, img_bytes, src->data, 0,
                               NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "write src: %s\n", gpu_error_string(err));
        return dst;
    }
    err = clEnqueueWriteBuffer(exec->queue, exec->buf_kern, CL_FALSE, 0, kern_bytes, kernel->data,
                               0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "write kern: %s\n", gpu_error_string(err));
        return dst;
    }

    int tiled;
    switch (mode) {
    case GPU_KERNEL_NAIVE:
        tiled = 0;
        break;
    case GPU_KERNEL_TILED:
        tiled = 1;
        break;
    case GPU_KERNEL_AUTO:
    default:
        tiled = (ksize >= TILED_KSIZE_MIN);
        break;
    }
    cl_kernel k = tiled ? exec->kern_tiled : exec->kern_naive;

    clSetKernelArg(k, 0, sizeof(cl_mem), &exec->buf_src);
    clSetKernelArg(k, 1, sizeof(cl_mem), &exec->buf_dst);
    clSetKernelArg(k, 2, sizeof(cl_mem), &exec->buf_kern);
    clSetKernelArg(k, 3, sizeof(int), &w);
    clSetKernelArg(k, 4, sizeof(int), &h);
    clSetKernelArg(k, 5, sizeof(int), &ksize);
    clSetKernelArg(k, 6, sizeof(int), &pad_int);
    if (tiled) {
        int    tile_w      = TILE + 2 * (ksize / 2);
        size_t local_bytes = (size_t)tile_w * tile_w * sizeof(float);
        clSetKernelArg(k, 7, local_bytes, NULL); /* __local */
    }

    size_t local_size[2]  = {TILE, TILE};
    size_t global_size[2] = {round_up((size_t)w, TILE), round_up((size_t)h, TILE)};

    err = clEnqueueNDRangeKernel(exec->queue, k, 2, NULL, global_size, local_size, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "enqueue kernel: %s\n", gpu_error_string(err));
        return dst;
    }

    dst.data = malloc(img_bytes);
    err = clEnqueueReadBuffer(exec->queue, exec->buf_dst, CL_TRUE, 0, img_bytes, dst.data, 0, NULL,
                              NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "read buffer: %s\n", gpu_error_string(err));
        free(dst.data);
        dst.data = NULL;
    }
    return dst;
}

FloatImage convolve_float_gpu_exec(const FloatImage *src, const Kernel *kernel, PadMode pad,
                                   GpuExec *exec)
{
    return convolve_float_gpu_exec_mode(src, kernel, pad, exec, GPU_KERNEL_AUTO);
}

ColorImage convolve_color_gpu_exec(const ColorImage *src, const Kernel *kernel, PadMode pad,
                                   GpuExec *exec)
{
    FloatImage r, g, b;
    image_color_split(src, &r, &g, &b);

    FloatImage dr = convolve_float_gpu_exec(&r, kernel, pad, exec);
    FloatImage dg = convolve_float_gpu_exec(&g, kernel, pad, exec);
    FloatImage db = convolve_float_gpu_exec(&b, kernel, pad, exec);

    image_float_free(&r);
    image_float_free(&g);
    image_float_free(&b);

    ColorImage dst = image_color_merge(&dr, &dg, &db);
    image_float_free(&dr);
    image_float_free(&dg);
    image_float_free(&db);
    return dst;
}

FloatImage convolve_float_gpu(const FloatImage *src, const Kernel *kernel, PadMode pad)
{
    GpuExec *exec = gpu_exec_create();
    if (!exec) {
        FloatImage dst = {NULL, src->width, src->height};
        return dst;
    }
    FloatImage dst = convolve_float_gpu_exec(src, kernel, pad, exec);
    gpu_exec_destroy(exec);
    return dst;
}

ColorImage convolve_color_gpu(const ColorImage *src, const Kernel *kernel, PadMode pad)
{
    GpuExec *exec = gpu_exec_create();
    if (!exec) {
        ColorImage dst = {NULL, src->width, src->height};
        return dst;
    }
    ColorImage dst = convolve_color_gpu_exec(src, kernel, pad, exec);
    gpu_exec_destroy(exec);
    return dst;
}
