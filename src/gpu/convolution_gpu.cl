/* Convolution kernels — OpenCL 1.2 */

#define PAD_ZERO_      0
#define PAD_REPLICATE_ 1
#define PAD_REFLECT_   2

static inline float sample(__global const float *src, int x, int y,
                           int w, int h, int pad)
{
    if (pad == PAD_REPLICATE_) {
        x = clamp(x, 0, w - 1);
        y = clamp(y, 0, h - 1);
        return src[y * w + x];
    } else if (pad == PAD_ZERO_) {
        if (x < 0 || x >= w || y < 0 || y >= h) return 0.0f;
        return src[y * w + x];
    } else { /* PAD_REFLECT_ */
        if (x < 0)     x = -x;
        else if (x >= w) x = 2 * w - x - 2;
        if (y < 0)     y = -y;
        else if (y >= h) y = 2 * h - y - 2;
        return src[y * w + x];
    }
}

__attribute__((reqd_work_group_size(8, 8, 1)))
__kernel void convolve_naive(
    __global const float *src,
    __global       float *dst,
    __global const float *kern,
    const int w, const int h,
    const int ksize, const int pad)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= w || y >= h) return;

    const int khalf = ksize / 2;
    float sum = 0.0f;
    for (int ky = 0; ky < ksize; ky++) {
        for (int kx = 0; kx < ksize; kx++) {
            sum += kern[ky * ksize + kx] *
                   sample(src, x + kx - khalf, y + ky - khalf, w, h, pad);
        }
    }
    dst[y * w + x] = sum;
}

#define TILE 8

__attribute__((reqd_work_group_size(TILE, TILE, 1)))
__kernel void convolve_tiled(
    __global const float *src,
    __global       float *dst,
    __global const float *kern,
    const int w, const int h,
    const int ksize, const int pad,
    __local        float *tile)   /* size = (TILE + 2*khalf)^2 floats */
{
    const int gx     = get_global_id(0);
    const int gy     = get_global_id(1);
    const int lx     = get_local_id(0);
    const int ly     = get_local_id(1);
    const int khalf  = ksize / 2;
    const int tile_w = TILE + 2 * khalf;

    const int ox = (int)get_group_id(0) * TILE - khalf;
    const int oy = (int)get_group_id(1) * TILE - khalf;
    const int tid = ly * TILE + lx;
    const int n_threads = TILE * TILE;
    const int n_tile    = tile_w * tile_w;
    for (int i = tid; i < n_tile; i += n_threads) {
        const int tx = i % tile_w;
        const int ty = i / tile_w;
        tile[i] = sample(src, ox + tx, oy + ty, w, h, pad);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (gx >= w || gy >= h) return;

    float sum = 0.0f;
    for (int ky = 0; ky < ksize; ky++)
        for (int kx = 0; kx < ksize; kx++)
            sum += kern[ky * ksize + kx] * tile[(ly + ky) * tile_w + (lx + kx)];

    dst[gy * w + gx] = sum;
}
