#ifndef PIPELINE_H
#define PIPELINE_H

#include "convolution/convolution.h"

typedef struct {
    char           **in_paths;
    char           **out_paths;
    int              n_images;
    const Kernel    *kernel;
    PadMode          pad;
    int              n_workers;
    int              n_gpu_workers;      /* OpenCL workers (default 0) */
    int              n_writers;          /* 0 or 1 → single writer (default) */
    int              threads_per_worker;
    ParMode          par_mode;
    int              tile_h, tile_w;
    int              queue_capacity;
} PipelineConfig;

void pipeline_run(const PipelineConfig *cfg);

#endif
