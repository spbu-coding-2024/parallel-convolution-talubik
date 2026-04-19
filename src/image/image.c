#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include "image.h"

GrayImage image_load_gray(const char *path)
{
    GrayImage img = {NULL, 0, 0};
    int channels;

    img.data = stbi_load(path, &img.width, &img.height, &channels, STBI_grey);

    if (img.data == NULL) {
        fprintf(stderr, "cannot load image '%s': %s\n",
                path, stbi_failure_reason());
    }

    return img;
}

int image_save_gray(const char *path, const GrayImage *img)
{
    int ok = 0;

    const char *ext = strrchr(path, '.');
    if (ext == NULL) {
        fprintf(stderr, "image_save_gray: no extension for '%s'\n", path);
        return -1;
    }

    if (strcmp(ext, ".png") == 0) {
        ok = stbi_write_png(path, img->width, img->height, 1, img->data, img->width);
    } else if (strcmp(ext, ".jpg") == 0 || strcmp(ext, ".jpeg") == 0) {
        ok = stbi_write_jpg(path, img->width, img->height, 1, img->data, 90);
    } else if (strcmp(ext, ".bmp") == 0) {
        ok = stbi_write_bmp(path, img->width, img->height, 1, img->data);
    } else {
        fprintf(stderr, "image_save_gray: unknown extension '%s'\n", ext);
        return -1;
    }

    if (ok == 0) {
        fprintf(stderr, "image_save_gray: could not save '%s'\n", path);
        return -1;
    }
    return 0;
}

void image_free(GrayImage *img)
{
    if (img->data != NULL) {
        stbi_image_free(img->data);
        img->data = NULL;
    }
    img->width  = 0;
    img->height = 0;
}
