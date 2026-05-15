#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/convolution/convolution.h"
#include "../src/image/image.h"
#ifdef HAVE_OPENCL
#include "../src/gpu/convolution_gpu.h"
#include "../src/gpu/gpu_ctx.h"
#include <math.h>
#endif

static int passed = 0;
static int failed = 0;

#define ASSERT(cond, msg)                                                                          \
    do {                                                                                           \
        if (cond) {                                                                                \
            printf("[PASS] %s\n", msg);                                                            \
            passed++;                                                                              \
        } else {                                                                                   \
            printf("[FAIL] %s\n", msg);                                                            \
            failed++;                                                                              \
        }                                                                                          \
    } while (0)

#define NUM_TESTS 100

static GrayImage make_image(int w, int h, unsigned char fill)
{
    GrayImage img = {malloc(w * h), w, h};
    memset(img.data, fill, w * h);
    return img;
}

static GrayImage make_random_image(int w, int h)
{
    GrayImage img = {malloc(w * h), w, h};
    for (int i = 0; i < w * h; i++)
        img.data[i] = rand() % 256;
    return img;
}

static void free_img(GrayImage *img)
{
    free(img->data);
    img->data = NULL;
}

static int images_equal(const GrayImage *a, const GrayImage *b)
{
    if (a->width != b->width || a->height != b->height) return 0;
    return memcmp(a->data, b->data, a->width * a->height) == 0;
}

static Kernel kernel_compose(const Kernel *a, const Kernel *b)
{
    int    size = a->size + b->size - 1;
    float *data = calloc(size * size, sizeof(float));
    for (int ay = 0; ay < a->size; ay++)
        for (int ax = 0; ax < a->size; ax++)
            for (int by = 0; by < b->size; by++)
                for (int bx = 0; bx < b->size; bx++)
                    data[(ay + by) * size + (ax + bx)] +=
                        a->data[ay * a->size + ax] * b->data[by * b->size + bx];
    Kernel c = {data, size};
    return c;
}

/* ---------tests--------- */

static void test_identity_kernel(void)
{
    float  data[] = {0, 0, 0, 0, 1, 0, 0, 0, 0};
    Kernel k      = {data, 3};

    int sizes[] = {4, 16, 64, 100};
    int ok      = 1;
    for (int s = 0; s < 4; s++) {
        GrayImage src = make_random_image(sizes[s], sizes[s]);
        GrayImage dst = convolve_gray(&src, &k, PAD_REPLICATE);
        if (!images_equal(&src, &dst)) ok = 0;
        free_img(&src);
        free_img(&dst);
    }
    ASSERT(ok, "identity kernel: result == source (different sizes)");
}

static void test_zero_kernel(void)
{
    float  data[] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    Kernel k      = {data, 3};

    GrayImage src = make_random_image(64, 64);
    GrayImage dst = convolve_gray(&src, &k, PAD_REPLICATE);

    int ok = 1;
    for (int i = 0; i < dst.width * dst.height; i++)
        if (dst.data[i] != 0) {
            ok = 0;
            break;
        }

    ASSERT(ok, "zero kernel: all pixels == 0");
    free_img(&src);
    free_img(&dst);
}

static void test_constant_image(void)
{
    float  data[] = {1 / 9.0f, 1 / 9.0f, 1 / 9.0f, 1 / 9.0f, 1 / 9.0f,
                     1 / 9.0f, 1 / 9.0f, 1 / 9.0f, 1 / 9.0f};
    Kernel k      = {data, 3};

    unsigned char fills[] = {0, 1, 128, 200, 255};
    int           ok      = 1;
    for (int f = 0; f < 5; f++) {
        GrayImage src = make_image(64, 64, fills[f]);
        GrayImage dst = convolve_gray(&src, &k, PAD_REPLICATE);
        for (int i = 0; i < src.width * src.height; i++) {
            int diff = (int)src.data[i] - (int)dst.data[i];
            if (diff < -1 || diff > 1) {
                ok = 0;
                break;
            }
        }
        free_img(&src);
        free_img(&dst);
    }
    ASSERT(ok, "constant image + normalized kernel: result == source (±1 float)");
}

static void test_kernel_zero_padding(void)
{
    float  data3[] = {0, 0, 0, 0, 1, 0, 0, 0, 0};
    float  data5[] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    Kernel k3      = {data3, 3};
    Kernel k5      = {data5, 5};

    GrayImage src  = make_random_image(64, 64);
    GrayImage dst3 = convolve_gray(&src, &k3, PAD_REPLICATE);
    GrayImage dst5 = convolve_gray(&src, &k5, PAD_REPLICATE);

    ASSERT(images_equal(&dst3, &dst5), "zero-padding kernel: 3x3 == 5x5 identity padded");

    free_img(&src);
    free_img(&dst3);
    free_img(&dst5);
}

static void test_shift_composition(void)
{
    float  shift_r[] = {0, 0, 0, 0, 0, 1, 0, 0, 0};
    float  shift_l[] = {0, 0, 0, 1, 0, 0, 0, 0, 0};
    Kernel kr        = {shift_r, 3};
    Kernel kl        = {shift_l, 3};

    GrayImage src = make_random_image(64, 64);
    GrayImage tmp = convolve_gray(&src, &kr, PAD_ZERO);
    GrayImage dst = convolve_gray(&tmp, &kl, PAD_ZERO);

    int ok = 1;
    for (int y = 2; y < src.height - 2; y++)
        for (int x = 2; x < src.width - 2; x++)
            if (src.data[y * src.width + x] != dst.data[y * dst.width + x]) {
                ok = 0;
                break;
            }

    ASSERT(ok, "shift right + shift left = identity (without zero padding)");

    free_img(&src);
    free_img(&tmp);
    free_img(&dst);
}

static void test_output_size(void)
{
    float  data[] = {0, 0, 0, 0, 1, 0, 0, 0, 0};
    Kernel k      = {data, 3};

    int sizes[] = {1, 3, 7, 16, 64, 100, 255};
    int ok      = 1;
    for (int i = 0; i < 7; i++) {
        GrayImage src = make_image(sizes[i], sizes[i], 128);
        GrayImage dst = convolve_gray(&src, &k, PAD_REPLICATE);
        if (dst.width != src.width || dst.height != src.height) ok = 0;
        free_img(&src);
        free_img(&dst);
    }
    ASSERT(ok, "output size: equals input size");
}

static void test_compositionality(void)
{
    float  blur_data[]    = {1 / 9.0f, 1 / 9.0f, 1 / 9.0f, 1 / 9.0f, 1 / 9.0f,
                             1 / 9.0f, 1 / 9.0f, 1 / 9.0f, 1 / 9.0f};
    float  sharpen_data[] = {0, -1, 0, -1, 5, -1, 0, -1, 0};
    Kernel a              = {blur_data, 3};
    Kernel b              = {sharpen_data, 3};
    Kernel c              = kernel_compose(&a, &b); /* 5x5 */

    GrayImage  src_gray = make_random_image(64, 64);
    FloatImage src      = image_to_float(&src_gray);
    FloatImage tmp      = convolve_float(&src, &a, PAD_ZERO);
    FloatImage two_step = convolve_float(&tmp, &b, PAD_ZERO);
    FloatImage one_step = convolve_float(&src, &c, PAD_ZERO);

    int margin = 3;
    int ok     = 1;
    for (int y = margin; y < src.height - margin && ok; y++)
        for (int x = margin; x < src.width - margin && ok; x++) {
            float diff = two_step.data[y * src.width + x] - one_step.data[y * src.width + x];
            if (diff < -0.01f || diff > 0.01f) ok = 0;
        }

    ASSERT(ok, "compositionality: (img * A) * B == img * (A * B)");

    free(c.data);
    free_img(&src_gray);
    image_float_free(&src);
    image_float_free(&tmp);
    image_float_free(&two_step);
    image_float_free(&one_step);
}

/* parallel == sequential*/
static void test_par_equals_seq(void)
{
    float  sharpen_data[] = {0, -1, 0, -1, 5, -1, 0, -1, 0};
    Kernel sharpen        = {sharpen_data, 3};

    int thread_counts[] = {1, 2, 4, 8};
    int ok              = 1;

    for (int t = 0; t < 4 && ok; t++) {
        int nt = thread_counts[t];

        GrayImage  base    = make_random_image(128, 128);
        FloatImage src_flt = image_to_float(&base);
        FloatImage seq_flt = convolve_float(&src_flt, &sharpen, PAD_ZERO);
        FloatImage par_flt = convolve_float_par(&src_flt, &sharpen, PAD_ZERO, nt, PAR_ROW, 0, 0);

        for (int i = 0; i < seq_flt.width * seq_flt.height && ok; i++)
            if (seq_flt.data[i] != par_flt.data[i]) ok = 0;

        free_img(&base);
        image_float_free(&src_flt);
        image_float_free(&seq_flt);
        image_float_free(&par_flt);
    }

    ASSERT(ok, "parallel == sequential (1,2,4,8 threads)");
}

static void test_par_modes(void)
{
    float  blur_data[] = {1 / 9.0f, 1 / 9.0f, 1 / 9.0f, 1 / 9.0f, 1 / 9.0f,
                          1 / 9.0f, 1 / 9.0f, 1 / 9.0f, 1 / 9.0f};
    Kernel blur        = {blur_data, 3};
    int    ok          = 1;

    GrayImage  base = make_random_image(128, 128);
    FloatImage src  = image_to_float(&base);
    FloatImage ref  = convolve_float(&src, &blur, PAD_REPLICATE);

    FloatImage par_row   = convolve_float_par(&src, &blur, PAD_REPLICATE, 4, PAR_ROW, 0, 0);
    FloatImage par_col   = convolve_float_par(&src, &blur, PAD_REPLICATE, 4, PAR_COL, 0, 0);
    FloatImage par_pixel = convolve_float_par(&src, &blur, PAD_REPLICATE, 4, PAR_PIXEL, 0, 0);
    FloatImage par_tile  = convolve_float_par(&src, &blur, PAD_REPLICATE, 4, PAR_TILE, 32, 32);

    int n = src.width * src.height;
    for (int i = 0; i < n && ok; i++) {
        if (ref.data[i] != par_row.data[i]) ok = 0;
        if (ref.data[i] != par_col.data[i]) ok = 0;
        if (ref.data[i] != par_pixel.data[i]) ok = 0;
        if (ref.data[i] != par_tile.data[i]) ok = 0;
    }

    ASSERT(ok, "PAR_ROW / PAR_COL / PAR_PIXEL / PAR_TILE == sequential");

    free_img(&base);
    image_float_free(&src);
    image_float_free(&ref);
    image_float_free(&par_row);
    image_float_free(&par_col);
    image_float_free(&par_pixel);
    image_float_free(&par_tile);
}

#ifdef HAVE_OPENCL
static int float_images_close(const FloatImage *a, const FloatImage *b, float eps)
{
    if (a->width != b->width || a->height != b->height) return 0;
    int n = a->width * a->height;
    for (int i = 0; i < n; i++)
        if (fabsf(a->data[i] - b->data[i]) > eps) return 0;
    return 1;
}

static void test_gpu_matches_cpu(void)
{
    float  sharpen_data[] = {0, -1, 0, -1, 5, -1, 0, -1, 0};
    Kernel sharpen        = {sharpen_data, 3};

    PadMode     pads[]      = {PAD_ZERO, PAD_REPLICATE, PAD_REFLECT};
    const char *pad_names[] = {"zero", "replicate", "reflect"};
    int         ok_all      = 1;

    GrayImage  base = make_random_image(128, 128);
    FloatImage src  = image_to_float(&base);

    for (int p = 0; p < 3; p++) {
        FloatImage cpu = convolve_float(&src, &sharpen, pads[p]);
        FloatImage gpu = convolve_float_gpu(&src, &sharpen, pads[p]);

        int ok = (gpu.data != NULL) && float_images_close(&cpu, &gpu, 1e-3f);
        if (!ok) {
            printf("[FAIL] gpu == cpu (pad=%s)\n", pad_names[p]);
            ok_all = 0;
        }

        image_float_free(&cpu);
        image_float_free(&gpu);
    }

    ASSERT(ok_all, "GPU == CPU (all pad modes, 3x3 sharpen)");

    free_img(&base);
    image_float_free(&src);
}

static void test_gpu_large_kernel(void)
{
    int    ksize = 11;
    float *kdata = malloc(ksize * ksize * sizeof(float));
    float  sum   = 0;
    for (int i = 0; i < ksize * ksize; i++) {
        kdata[i] = (i * 7 + 3) % 17 / 17.0f;
        sum += kdata[i];
    }
    for (int i = 0; i < ksize * ksize; i++)
        kdata[i] /= sum;
    Kernel k = {kdata, ksize};

    GrayImage  base = make_random_image(256, 256);
    FloatImage src  = image_to_float(&base);

    FloatImage cpu = convolve_float(&src, &k, PAD_REPLICATE);
    FloatImage gpu = convolve_float_gpu(&src, &k, PAD_REPLICATE);

    int ok = (gpu.data != NULL) && float_images_close(&cpu, &gpu, 1e-3f);
    ASSERT(ok, "GPU == CPU (11x11 kernel, replicate, 256x256)");

    free(kdata);
    free_img(&base);
    image_float_free(&src);
    image_float_free(&cpu);
    image_float_free(&gpu);
}
#endif

/* --- main --- */

int main(void)
{
    printf("=== convolution tests ===\n\n");

    for (int i = 0; i < NUM_TESTS; i++) {
        test_identity_kernel();
        test_zero_kernel();
        test_constant_image();
        test_kernel_zero_padding();
        test_shift_composition();
        test_output_size();
        test_compositionality();
        test_par_equals_seq();
        test_par_modes();
    }

#ifdef HAVE_OPENCL
    test_gpu_matches_cpu();
    test_gpu_large_kernel();
    gpu_shutdown();
#endif

    printf("\n%d passed, %d failed\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
