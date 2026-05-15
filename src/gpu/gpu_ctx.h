#ifndef GPU_CTX_H
#define GPU_CTX_H

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

int  gpu_init(void);
void gpu_shutdown(void);
int  gpu_is_available(void);

cl_context       gpu_context(void);
cl_device_id     gpu_device(void);
cl_program       gpu_program(void);
cl_command_queue gpu_default_queue(void);


cl_command_queue gpu_make_queue(void);

const char *gpu_error_string(cl_int err);

#endif
