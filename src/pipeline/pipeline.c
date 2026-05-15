#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>

#include "pipeline.h"
#include "queue.h"
#include "image/image.h"
#ifdef HAVE_OPENCL
#include "gpu/convolution_gpu.h"
#include "gpu/gpu_ctx.h"
#endif

typedef struct {
    int         is_color;
    FloatImage  r, g, b;
    const char *out_path;
} Item;

typedef struct {
    const PipelineConfig *cfg;
    Queue                 read_q;
    Queue                 write_q;
} Ctx;

static void *reader_fn(void *arg)
{
    Ctx                  *ctx = arg;
    const PipelineConfig *cfg = ctx->cfg;

    for (int i = 0; i < cfg->n_images; i++) {
        int channels = image_channels(cfg->in_paths[i]);
        if (channels <= 0) {
            fprintf(stderr, "reader: cannot open %s, skipping\n", cfg->in_paths[i]);
            continue;
        }

        Item *it     = malloc(sizeof *it);
        it->out_path = cfg->out_paths[i];

        if (channels >= 3) {
            ColorImage c = image_load_color(cfg->in_paths[i]);
            image_color_split(&c, &it->r, &it->g, &it->b);
            image_color_free(&c);
            it->is_color = 1;
        } else {
            GrayImage gray = image_load_gray(cfg->in_paths[i]);
            it->r          = image_to_float(&gray);
            image_free(&gray);
            it->is_color = 0;
        }

        queue_push(&ctx->read_q, it);
    }

    int total_workers = cfg->n_workers + cfg->n_gpu_workers;
    for (int i = 0; i < total_workers; i++)
        queue_push(&ctx->read_q, NULL);

    return NULL;
}

typedef struct { Ctx *ctx; } WorkerArg;

static FloatImage convolve_one(const FloatImage *src, const PipelineConfig *cfg)
{
    if (cfg->threads_per_worker > 1)
        return convolve_float_par(src, cfg->kernel, cfg->pad,
                                  cfg->threads_per_worker, cfg->par_mode,
                                  cfg->tile_h, cfg->tile_w);
    return convolve_float(src, cfg->kernel, cfg->pad);
}

static void process_channel(FloatImage *ch, const PipelineConfig *cfg)
{
    FloatImage dst = convolve_one(ch, cfg);
    image_float_free(ch);
    *ch = dst;
}

static void *worker_fn(void *arg)
{
    WorkerArg            *wa  = arg;
    Ctx                  *ctx = wa->ctx;
    const PipelineConfig *cfg = ctx->cfg;

    while (1) {
        Item *it = queue_pop(&ctx->read_q);
        if (!it) break;

        process_channel(&it->r, cfg);
        if (it->is_color) {
            process_channel(&it->g, cfg);
            process_channel(&it->b, cfg);
        }

        queue_push(&ctx->write_q, it);
    }

    free(wa);
    return NULL;
}

#ifdef HAVE_OPENCL
typedef struct { Ctx *ctx; GpuExec *exec; } GpuWorkerArg;

static void process_channel_gpu(FloatImage *ch, const PipelineConfig *cfg, GpuExec *exec)
{
    FloatImage dst = convolve_float_gpu_exec(ch, cfg->kernel, cfg->pad, exec);
    image_float_free(ch);
    *ch = dst;
}

static void *gpu_worker_fn(void *arg)
{
    GpuWorkerArg         *ga   = arg;
    Ctx                  *ctx  = ga->ctx;
    GpuExec              *exec = ga->exec;
    const PipelineConfig *cfg  = ctx->cfg;

    while (1) {
        Item *it = queue_pop(&ctx->read_q);
        if (!it) break;

        process_channel_gpu(&it->r, cfg, exec);
        if (it->is_color) {
            process_channel_gpu(&it->g, cfg, exec);
            process_channel_gpu(&it->b, cfg, exec);
        }

        queue_push(&ctx->write_q, it);
    }

    gpu_exec_destroy(exec);
    free(ga);
    return NULL;
}
#endif

static void *writer_fn(void *arg)
{
    Ctx *ctx = arg;

    while (1) {
        Item *it = queue_pop(&ctx->write_q);
        if (!it) break;

        if (it->is_color) {
            ColorImage out = image_color_merge(&it->r, &it->g, &it->b);
            if (image_save_color(it->out_path, &out) != 0)
                fprintf(stderr, "writer: failed to save %s\n", it->out_path);
            image_color_free(&out);
            image_float_free(&it->r);
            image_float_free(&it->g);
            image_float_free(&it->b);
        } else {
            GrayImage out = image_to_gray(&it->r);
            if (image_save_gray(it->out_path, &out) != 0)
                fprintf(stderr, "writer: failed to save %s\n", it->out_path);
            image_free(&out);
            image_float_free(&it->r);
        }
        free(it);
    }

    return NULL;
}

void pipeline_run(const PipelineConfig *cfg)
{
    int total_workers = cfg->n_workers + cfg->n_gpu_workers;
    if (total_workers < 1) {
        fprintf(stderr, "pipeline_run: need at least one worker "
                        "(n_workers=%d, n_gpu_workers=%d)\n",
                cfg->n_workers, cfg->n_gpu_workers);
        return;
    }
#ifndef HAVE_OPENCL
    if (cfg->n_gpu_workers > 0) {
        fprintf(stderr, "pipeline_run: built without OpenCL, n_gpu_workers=%d ignored\n",
                cfg->n_gpu_workers);
    }
#endif

    Ctx ctx;
    ctx.cfg = cfg;
    queue_init(&ctx.read_q,  cfg->queue_capacity);
    queue_init(&ctx.write_q, cfg->queue_capacity);

    int n_writers = cfg->n_writers > 0 ? cfg->n_writers : 1;

    pthread_t *writers = malloc(n_writers * sizeof(pthread_t));
    for (int i = 0; i < n_writers; i++)
        pthread_create(&writers[i], NULL, writer_fn, &ctx);

    pthread_t *workers = malloc(cfg->n_workers * sizeof(pthread_t));
    for (int i = 0; i < cfg->n_workers; i++) {
        WorkerArg *wa = malloc(sizeof *wa);
        wa->ctx       = &ctx;
        pthread_create(&workers[i], NULL, worker_fn, wa);
    }

#ifdef HAVE_OPENCL
    pthread_t *gpu_workers = NULL;
    if (cfg->n_gpu_workers > 0) {
        gpu_workers = malloc(cfg->n_gpu_workers * sizeof(pthread_t));
        for (int i = 0; i < cfg->n_gpu_workers; i++) {
            GpuWorkerArg *ga = malloc(sizeof *ga);
            ga->ctx          = &ctx;
            ga->exec         = gpu_exec_create();
            pthread_create(&gpu_workers[i], NULL, gpu_worker_fn, ga);
        }
    }
#endif

    reader_fn(&ctx);

    for (int i = 0; i < cfg->n_workers; i++)
        pthread_join(workers[i], NULL);

#ifdef HAVE_OPENCL
    if (gpu_workers) {
        for (int i = 0; i < cfg->n_gpu_workers; i++)
            pthread_join(gpu_workers[i], NULL);
        free(gpu_workers);
    }
#endif

    /* all items are in write_q — send one sentinel per writer */
    for (int i = 0; i < n_writers; i++)
        queue_push(&ctx.write_q, NULL);

    for (int i = 0; i < n_writers; i++)
        pthread_join(writers[i], NULL);

    free(workers);
    free(writers);
    queue_destroy(&ctx.read_q);
    queue_destroy(&ctx.write_q);
}
