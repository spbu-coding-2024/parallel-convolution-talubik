#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "image/image.h"
#include "convolution/convolution.h"
#include "filters/kernels.h"

static void usage(const char *prog)
{
    fprintf(stderr,
        "Usage: %s -i INPUT -o OUTPUT -k KERNEL [-p PAD]\n"
        "\n"
        "  -i INPUT   input image (png, jpg, bmp)\n"
        "  -o OUTPUT  output image (png, jpg, bmp)\n"
        "  -k KERNEL  kernel: box_blur, gaussian_blur, sharpen, edge, emboss\n"
        "  -p PAD     padding: zero, replicate (default), reflect\n",
        prog);
}

static PadMode parse_pad(const char *s)
{
    if (strcmp(s, "zero")      == 0) return PAD_ZERO;
    if (strcmp(s, "reflect")   == 0) return PAD_REFLECT;
    return PAD_REPLICATE;
}

int main(int argc, char *argv[])
{
    const char *input  = NULL;
    const char *output = NULL;
    const char *kname  = NULL;
    const char *pname  = "replicate";

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) input  = argv[++i];
        else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) output = argv[++i];
        else if (strcmp(argv[i], "-k") == 0 && i + 1 < argc) kname  = argv[++i];
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) pname  = argv[++i];
        else { usage(argv[0]); return 1; }
    }

    if (!input || !output || !kname) {
        usage(argv[0]);
        return 1;
    }

    Kernel kernel = kernel_by_name(kname);
    if (kernel.data == NULL) {
        fprintf(stderr, "unknown kernel: %s\n", kname);
        return 1;
    }

    PadMode pad = parse_pad(pname);

    GrayImage src = image_load_gray(input);
    if (src.data == NULL) return 1;

    printf("loaded: %s (%dx%d)\n", input, src.width, src.height);

    GrayImage dst = convolve_gray(&src, &kernel, pad);
    image_free(&src);

    if (dst.data == NULL) return 1;

    if (image_save_gray(output, &dst) != 0) {
        image_free(&dst);
        return 1;
    }

    image_free(&dst);
    printf("saved:  %s\n", output);
    return 0;
}
