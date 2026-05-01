#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/convolution/convolution.h"
#include "../src/image/image.h"

static int passed = 0;
static int failed = 0;

#define ASSERT(cond, msg) \
    do { \
        if (cond) { printf("[PASS] %s\n", msg); passed++; } \
        else      { printf("[FAIL] %s\n", msg); failed++; } \
    } while (0)

#define NUM_TESTS 100

static GrayImage make_image(int w, int h, unsigned char fill)
{
    GrayImage img = { malloc(w * h), w, h };
    memset(img.data, fill, w * h);
    return img;
}

static GrayImage make_random_image(int w, int h)
{
    GrayImage img = { malloc(w * h), w, h };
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
    int size = a->size + b->size - 1;
    float *data = calloc(size * size, sizeof(float));
    for (int ay = 0; ay < a->size; ay++)
        for (int ax = 0; ax < a->size; ax++)
            for (int by = 0; by < b->size; by++)
                for (int bx = 0; bx < b->size; bx++)
                    data[(ay+by) * size + (ax+bx)] +=
                        a->data[ay * a->size + ax] * b->data[by * b->size + bx];
    Kernel c = { data, size };
    return c;
}

/* ---------tests--------- */

static void test_identity_kernel(void)
{
    float data[] = { 0,0,0, 0,1,0, 0,0,0 };
    Kernel k = { data, 3 };

    int sizes[] = { 4, 16, 64, 100 };
    int ok = 1;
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
    float data[] = { 0,0,0, 0,0,0, 0,0,0 };
    Kernel k = { data, 3 };

    GrayImage src = make_random_image(64, 64);
    GrayImage dst = convolve_gray(&src, &k, PAD_REPLICATE);

    int ok = 1;
    for (int i = 0; i < dst.width * dst.height; i++)
        if (dst.data[i] != 0) { ok = 0; break; }

    ASSERT(ok, "zero kernel: all pixels == 0");
    free_img(&src);
    free_img(&dst);
}

static void test_constant_image(void)
{
    float data[] = { 1/9.0f,1/9.0f,1/9.0f, 1/9.0f,1/9.0f,1/9.0f, 1/9.0f,1/9.0f,1/9.0f };
    Kernel k = { data, 3 };

    unsigned char fills[] = { 0, 1, 128, 200, 255 };
    int ok = 1;
    for (int f = 0; f < 5; f++) {
        GrayImage src = make_image(64, 64, fills[f]);
        GrayImage dst = convolve_gray(&src, &k, PAD_REPLICATE);
        for (int i = 0; i < src.width * src.height; i++) {
            int diff = (int)src.data[i] - (int)dst.data[i];
            if (diff < -1 || diff > 1) { ok = 0; break; }
        }
        free_img(&src);
        free_img(&dst);
    }
    ASSERT(ok, "constant image + normalized kernel: result == source (±1 float)");
}

static void test_kernel_zero_padding(void)
{
    float data3[] = { 0,0,0, 0,1,0, 0,0,0 };
    float data5[] = {
        0,0,0,0,0,
        0,0,0,0,0,
        0,0,1,0,0,
        0,0,0,0,0,
        0,0,0,0,0
    };
    Kernel k3 = { data3, 3 };
    Kernel k5 = { data5, 5 };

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
    float shift_r[] = { 0,0,0, 0,0,1, 0,0,0 };
    float shift_l[] = { 0,0,0, 1,0,0, 0,0,0 };
    Kernel kr = { shift_r, 3 };
    Kernel kl = { shift_l, 3 };

    GrayImage src  = make_random_image(64, 64);
    GrayImage tmp  = convolve_gray(&src, &kr, PAD_ZERO);
    GrayImage dst  = convolve_gray(&tmp, &kl, PAD_ZERO);

    int ok = 1;
    for (int y = 2; y < src.height - 2; y++)
        for (int x = 2; x < src.width - 2; x++)
            if (src.data[y * src.width + x] != dst.data[y * dst.width + x])
                { ok = 0; break; }

    ASSERT(ok, "shift right + shift left = identity (without zero padding)");

    free_img(&src);
    free_img(&tmp);
    free_img(&dst);
}

static void test_output_size(void)
{
    float data[] = { 0,0,0, 0,1,0, 0,0,0 };
    Kernel k = { data, 3 };

    int sizes[] = { 1, 3, 7, 16, 64, 100, 255 };
    int ok = 1;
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
    float blur_data[] = {
        1/9.0f,1/9.0f,1/9.0f,
        1/9.0f,1/9.0f,1/9.0f,
        1/9.0f,1/9.0f,1/9.0f
    };
    float sharpen_data[] = { 0,-1,0, -1,5,-1, 0,-1,0 };
    Kernel a = { blur_data,    3 };
    Kernel b = { sharpen_data, 3 };
    Kernel c = kernel_compose(&a, &b);  /* 5x5 */

    GrayImage  src_gray  = make_random_image(64, 64);
    FloatImage src       = image_to_float(&src_gray);
    FloatImage tmp       = convolve_float(&src, &a, PAD_ZERO);
    FloatImage two_step  = convolve_float(&tmp, &b, PAD_ZERO);
    FloatImage one_step  = convolve_float(&src, &c, PAD_ZERO);

    int margin = 3;
    int ok = 1;
    for (int y = margin; y < src.height - margin && ok; y++)
        for (int x = margin; x < src.width - margin && ok; x++) {
            float diff = two_step.data[y * src.width + x]
                       - one_step.data[y * src.width + x];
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
    }

    printf("\n%d passed, %d failed\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
