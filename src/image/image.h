#ifndef IMAGE_H
#define IMAGE_H

typedef struct {
    unsigned char *data;
    int            width;
    int            height;
} GrayImage;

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

#endif /* IMAGE_H */
