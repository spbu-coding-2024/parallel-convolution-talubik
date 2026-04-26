#ifndef IMAGE_H
#define IMAGE_H

typedef struct {
    unsigned char *data;
    int            width;
    int            height;
} GrayImage;

typedef struct {
    unsigned char *data;
    int            width;
    int            height;
} ColorImage;

typedef struct {
    float *data;
    int    width;
    int    height;
} FloatImage;

GrayImage  image_load_gray(const char *path);
int        image_save_gray(const char *path, const GrayImage *img);
void       image_free(GrayImage *img);
FloatImage image_to_float(const GrayImage *src);
GrayImage  image_to_gray(const FloatImage *src);
void       image_float_free(FloatImage *img);

ColorImage image_load_color(const char *path);
int        image_save_color(const char *path, const ColorImage *img);
void       image_color_free(ColorImage *img);

int        image_channels(const char *path);
void       image_color_split(const ColorImage *src, FloatImage *r, FloatImage *g, FloatImage *b);
ColorImage image_color_merge(const FloatImage *r, const FloatImage *g, const FloatImage *b);

#endif /* IMAGE_H */
