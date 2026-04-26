# Image Convolution

2D image convolution in C with sequential and OpenMP parallel implementations.

## Features

- Sequential and parallel convolution (`convolve_float`, `convolve_float_par`)
- Grayscale and RGB color images
- Three padding modes: `zero`, `replicate`, `reflect`
- Four parallel strategies: `row`, `col`, `pixel`, `tile`
- Repeat filter N times (`-s N`)

## Build

```sh
make        # build main binary
make test   # build and run tests (900 cases)
make bench  # build benchmark binary
```

Requires GCC and OpenMP (`libomp-dev` on Ubuntu).

## Usage

```
./build/convolution -i INPUT -o OUTPUT -k KERNEL [options]

Options:
  -k KERNEL   box_blur | gaussian_blur | sharpen | edge | emboss
  -p PAD      zero | replicate | reflect  (default: replicate)
  -j N        number of threads           (default: 1, sequential)
  -m MODE     row | col | pixel | tile    (default: row)
  -T TH,TW    tile height and width       (default: 64,64)
  -s N        apply filter N times        (default: 1)
```

### Examples

```sh
# sequential gaussian blur
./build/convolution -i photo.jpg -o out.jpg -k gaussian_blur

# parallel with 4 threads, tile mode
./build/convolution -i photo.jpg -o out.jpg -k sharpen -j 4 -m tile -T 64,64

# apply edge filter 3 times
./build/convolution -i photo.jpg -o out.jpg -k edge -s 3
```

## Kernels

| Name           | Effect                        |
|----------------|-------------------------------|
| `box_blur`     | Simple 3×3 average blur       |
| `gaussian_blur`| Weighted 3×3 Gaussian blur    |
| `sharpen`      | Increase local contrast       |
| `edge`         | Edge detection (Laplacian)    |
| `emboss`       | Emboss / relief effect        |

## Project layout

```
src/
  convolution/   convolution.c / convolution_par.c / convolution.h
  image/         image.c / image.h  (load, save, float/gray/color convert)
  filters/       kernels.h  (predefined kernel data)
  main.c
test/
  test_convolution.c
bench/
  bench.c        timing harness
  run.sh         run benchmark and save results.csv
  plot.py        plot results.csv → results.png
```

## Benchmark

```sh
cd bench
./run.sh path/to/image.jpg 8 5   # max 8 threads, 5 runs each
python3 plot.py                   # generate results.png
```

See [bench/README.md](bench/README.md) for details.
