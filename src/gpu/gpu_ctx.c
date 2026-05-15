#include "gpu_ctx.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static pthread_mutex_t   g_lock        = PTHREAD_MUTEX_INITIALIZER;
static int               g_initialized = 0;
static cl_context        g_ctx         = NULL;
static cl_device_id      g_device      = NULL;
static cl_program        g_program     = NULL;
static cl_command_queue  g_queue       = NULL;

static const char *KERNEL_PATH = "src/gpu/convolution_gpu.cl";

static char *load_file(const char *path, size_t *out_size)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc(size + 1);
    if (fread(buf, 1, size, f) != (size_t)size) { free(buf); fclose(f); return NULL; }
    buf[size] = 0;
    fclose(f);
    if (out_size) *out_size = (size_t)size;
    return buf;
}

static cl_device_id pick_device(void)
{
    cl_uint nplatforms = 0;
    clGetPlatformIDs(0, NULL, &nplatforms);
    if (nplatforms == 0) return NULL;

    cl_platform_id *plats = malloc(nplatforms * sizeof(cl_platform_id));
    clGetPlatformIDs(nplatforms, plats, NULL);

    cl_device_id dev = NULL;
    /* prefer GPU; fall back to any other device (e.g. POCL CPU) */
    for (cl_uint i = 0; i < nplatforms; i++)
        if (clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 1, &dev, NULL) == CL_SUCCESS)
            goto done;
    for (cl_uint i = 0; i < nplatforms; i++)
        if (clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_ALL, 1, &dev, NULL) == CL_SUCCESS)
            goto done;
done:
    free(plats);
    return dev;
}

int gpu_init(void)
{
    pthread_mutex_lock(&g_lock);
    if (g_initialized) { pthread_mutex_unlock(&g_lock); return 0; }

    cl_int err;

    g_device = pick_device();
    if (!g_device) {
        fprintf(stderr, "gpu_init: no OpenCL device found\n");
        goto fail;
    }

    char dev_name[256] = {0};
    clGetDeviceInfo(g_device, CL_DEVICE_NAME, sizeof(dev_name), dev_name, NULL);
    fprintf(stderr, "gpu_init: using device '%s'\n", dev_name);

    g_ctx = clCreateContext(NULL, 1, &g_device, NULL, NULL, &err);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "gpu_init: clCreateContext: %s\n", gpu_error_string(err));
        goto fail;
    }

    g_queue = clCreateCommandQueue(g_ctx, g_device, 0, &err);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "gpu_init: clCreateCommandQueue: %s\n", gpu_error_string(err));
        goto fail;
    }

    size_t src_size = 0;
    char  *src      = load_file(KERNEL_PATH, &src_size);
    if (!src) {
        fprintf(stderr, "gpu_init: cannot read %s\n", KERNEL_PATH);
        goto fail;
    }

    g_program = clCreateProgramWithSource(g_ctx, 1, (const char **)&src, &src_size, &err);
    free(src);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "gpu_init: clCreateProgramWithSource: %s\n", gpu_error_string(err));
        goto fail;
    }

    err = clBuildProgram(g_program, 1, &g_device, "-cl-std=CL1.2", NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t log_size = 0;
        clGetProgramBuildInfo(g_program, g_device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
        char *log = malloc(log_size + 1);
        clGetProgramBuildInfo(g_program, g_device, CL_PROGRAM_BUILD_LOG, log_size, log, NULL);
        log[log_size] = 0;
        fprintf(stderr, "gpu_init: clBuildProgram failed:\n%s\n", log);
        free(log);
        goto fail;
    }

    g_initialized = 1;
    pthread_mutex_unlock(&g_lock);
    return 0;

fail:
    if (g_program) { clReleaseProgram(g_program);      g_program = NULL; }
    if (g_queue)   { clReleaseCommandQueue(g_queue);   g_queue   = NULL; }
    if (g_ctx)     { clReleaseContext(g_ctx);          g_ctx     = NULL; }
    g_device = NULL;
    pthread_mutex_unlock(&g_lock);
    return -1;
}

void gpu_shutdown(void)
{
    pthread_mutex_lock(&g_lock);
    if (g_program) clReleaseProgram(g_program);
    if (g_queue)   clReleaseCommandQueue(g_queue);
    if (g_ctx)     clReleaseContext(g_ctx);
    g_program = NULL; g_queue = NULL; g_ctx = NULL; g_device = NULL;
    g_initialized = 0;
    pthread_mutex_unlock(&g_lock);
}

int               gpu_is_available(void)  { return g_initialized; }
cl_context        gpu_context(void)       { return g_ctx; }
cl_device_id      gpu_device(void)        { return g_device; }
cl_program        gpu_program(void)       { return g_program; }
cl_command_queue  gpu_default_queue(void) { return g_queue; }

cl_command_queue gpu_make_queue(void)
{
    if (!g_initialized && gpu_init() != 0) return NULL;
    cl_int err;
    cl_command_queue q = clCreateCommandQueue(g_ctx, g_device, 0, &err);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "gpu_make_queue: %s\n", gpu_error_string(err));
        return NULL;
    }
    return q;
}

const char *gpu_error_string(cl_int err)
{
    switch (err) {
    case CL_SUCCESS:                          return "CL_SUCCESS";
    case CL_DEVICE_NOT_FOUND:                 return "CL_DEVICE_NOT_FOUND";
    case CL_DEVICE_NOT_AVAILABLE:             return "CL_DEVICE_NOT_AVAILABLE";
    case CL_COMPILER_NOT_AVAILABLE:           return "CL_COMPILER_NOT_AVAILABLE";
    case CL_MEM_OBJECT_ALLOCATION_FAILURE:    return "CL_MEM_OBJECT_ALLOCATION_FAILURE";
    case CL_OUT_OF_RESOURCES:                 return "CL_OUT_OF_RESOURCES";
    case CL_OUT_OF_HOST_MEMORY:               return "CL_OUT_OF_HOST_MEMORY";
    case CL_BUILD_PROGRAM_FAILURE:            return "CL_BUILD_PROGRAM_FAILURE";
    case CL_INVALID_VALUE:                    return "CL_INVALID_VALUE";
    case CL_INVALID_DEVICE:                   return "CL_INVALID_DEVICE";
    case CL_INVALID_CONTEXT:                  return "CL_INVALID_CONTEXT";
    case CL_INVALID_QUEUE_PROPERTIES:         return "CL_INVALID_QUEUE_PROPERTIES";
    case CL_INVALID_COMMAND_QUEUE:            return "CL_INVALID_COMMAND_QUEUE";
    case CL_INVALID_MEM_OBJECT:               return "CL_INVALID_MEM_OBJECT";
    case CL_INVALID_BUFFER_SIZE:              return "CL_INVALID_BUFFER_SIZE";
    case CL_INVALID_KERNEL_NAME:              return "CL_INVALID_KERNEL_NAME";
    case CL_INVALID_KERNEL_DEFINITION:        return "CL_INVALID_KERNEL_DEFINITION";
    case CL_INVALID_KERNEL:                   return "CL_INVALID_KERNEL";
    case CL_INVALID_ARG_INDEX:                return "CL_INVALID_ARG_INDEX";
    case CL_INVALID_ARG_VALUE:                return "CL_INVALID_ARG_VALUE";
    case CL_INVALID_ARG_SIZE:                 return "CL_INVALID_ARG_SIZE";
    case CL_INVALID_KERNEL_ARGS:              return "CL_INVALID_KERNEL_ARGS";
    case CL_INVALID_WORK_DIMENSION:           return "CL_INVALID_WORK_DIMENSION";
    case CL_INVALID_WORK_GROUP_SIZE:          return "CL_INVALID_WORK_GROUP_SIZE";
    case CL_INVALID_WORK_ITEM_SIZE:           return "CL_INVALID_WORK_ITEM_SIZE";
    case CL_INVALID_GLOBAL_OFFSET:            return "CL_INVALID_GLOBAL_OFFSET";
    case CL_INVALID_EVENT_WAIT_LIST:          return "CL_INVALID_EVENT_WAIT_LIST";
    case CL_INVALID_OPERATION:                return "CL_INVALID_OPERATION";
    default:                                  return "CL_UNKNOWN_ERROR";
    }
}
