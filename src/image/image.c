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
    int       channels;

    img.data = stbi_load(path, &img.width, &img.height, &channels, STBI_grey);

    if (img.data == NULL) {
        fprintf(stderr, "cannot load image '%s': %s\n", path, stbi_failure_reason());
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

FloatImage image_to_float(const GrayImage *src)
{
    FloatImage dst = {NULL, src->width, src->height};
    dst.data       = malloc(src->width * src->height * sizeof(float));
    if (dst.data == NULL) return dst;
    for (int i = 0; i < src->width * src->height; i++)
        dst.data[i] = (float)src->data[i];
    return dst;
}

GrayImage image_to_gray(const FloatImage *src)
{
    GrayImage dst = {NULL, src->width, src->height};
    dst.data      = malloc(src->width * src->height * sizeof(unsigned char));
    if (dst.data == NULL) return dst;
    for (int i = 0; i < src->width * src->height; i++) {
        float v = src->data[i];
        if (v < 0.0f) v = 0.0f;
        if (v > 255.0f) v = 255.0f;
        dst.data[i] = (unsigned char)v;
    }
    return dst;
}

void image_float_free(FloatImage *img)
{
    free(img->data);
    img->data  = NULL;
    img->width = img->height = 0;
}

ColorImage image_load_color(const char *path)
{
    ColorImage img = {NULL, 0, 0};
    int        channels;
    img.data = stbi_load(path, &img.width, &img.height, &channels, STBI_rgb);
    if (img.data == NULL)
        fprintf(stderr, "cannot load image '%s': %s\n", path, stbi_failure_reason());
    return img;
}

int image_save_color(const char *path, const ColorImage *img)
{
    int         ok  = 0;
    const char *ext = strrchr(path, '.');
    if (ext == NULL) {
        fprintf(stderr, "image_save_color: no extension for '%s'\n", path);
        return -1;
    }
    if (strcmp(ext, ".png") == 0)
        ok = stbi_write_png(path, img->width, img->height, 3, img->data, img->width * 3);
    else if (strcmp(ext, ".jpg") == 0 || strcmp(ext, ".jpeg") == 0)
        ok = stbi_write_jpg(path, img->width, img->height, 3, img->data, 90);
    else if (strcmp(ext, ".bmp") == 0)
        ok = stbi_write_bmp(path, img->width, img->height, 3, img->data);
    else {
        fprintf(stderr, "image_save_color: unknown extension '%s'\n", ext);
        return -1;
    }
    if (ok == 0) {
        fprintf(stderr, "image_save_color: could not save '%s'\n", path);
        return -1;
    }
    return 0;
}

void image_color_free(ColorImage *img)
{
    if (img->data) {
        stbi_image_free(img->data);
        img->data = NULL;
    }
    img->width = img->height = 0;
}

int image_channels(const char *path)
{
    int w, h, c;
    if (!stbi_info(path, &w, &h, &c)) return 0;
    return c;
}

void image_color_split(const ColorImage *src, FloatImage *r, FloatImage *g, FloatImage *b)
{
    int n    = src->width * src->height;
    r->width = g->width = b->width = src->width;
    r->height = g->height = b->height = src->height;
    r->data                           = malloc(n * sizeof(float));
    g->data                           = malloc(n * sizeof(float));
    b->data                           = malloc(n * sizeof(float));
    for (int i = 0; i < n; i++) {
        r->data[i] = src->data[i * 3 + 0];
        g->data[i] = src->data[i * 3 + 1];
        b->data[i] = src->data[i * 3 + 2];
    }
}

ColorImage image_color_merge(const FloatImage *r, const FloatImage *g, const FloatImage *b)
{
    ColorImage dst = {NULL, r->width, r->height};
    int        n   = r->width * r->height;
    dst.data       = malloc(n * 3);
    if (!dst.data) return dst;
    for (int i = 0; i < n; i++) {
        float rv = r->data[i], gv = g->data[i], bv = b->data[i];
        if (rv < 0.0f)
            rv = 0.0f;
        else if (rv > 255.0f)
            rv = 255.0f;
        if (gv < 0.0f)
            gv = 0.0f;
        else if (gv > 255.0f)
            gv = 255.0f;
        if (bv < 0.0f)
            bv = 0.0f;
        else if (bv > 255.0f)
            bv = 255.0f;
        dst.data[i * 3 + 0] = (unsigned char)rv;
        dst.data[i * 3 + 1] = (unsigned char)gv;
        dst.data[i * 3 + 2] = (unsigned char)bv;
    }
    return dst;
}
