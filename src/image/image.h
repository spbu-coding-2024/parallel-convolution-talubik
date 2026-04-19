#ifndef IMAGE_H
#define IMAGE_H

typedef struct {
    unsigned char *data; 
    int            width;
    int            height;
} GrayImage;

GrayImage image_load_gray(const char *path);

int image_save_gray(const char *path, const GrayImage *img);

void image_free(GrayImage *img);

#endif /* IMAGE_H */
