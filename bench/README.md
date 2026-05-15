# Benchmark

Measures convolution throughput across parallel modes and thread counts.

## Build

```sh
make bench   # from repo root
```

## Run

```sh
bench/run.sh [max_threads] [runs]
```

Runs the benchmark for every image in `bench/images/`, saves one CSV per image to `bench/results/`.

- `max_threads` — upper bound on thread count, tested as powers of 2 (default: 8)
- `runs` — timed repetitions per configuration, mean is reported (default: 100)

### Example

```sh
bench/run.sh 8 100
python3 bench/plot.py
```

## Plot

```sh
python3 bench/plot.py
```

Reads all `bench/results/*.csv` and saves `bench/results/results.png`.

```sh
python3 bench/plot.py a.csv b.csv   # explicit files
```

Requires `matplotlib`:

```sh
pip install matplotlib
```

## Results

![results](results/results.png)

### Configuration

| Parameter     | Value                                      |
|---------------|--------------------------------------------|
| CPU           | AMD Ryzen 7 5700U                          |
| Cores / Threads | 8 cores / 16 threads (SMT)               |
| L1d / L2 / L3 | 256 KiB / 4 MiB / 8 MiB                  |
| RAM           | 14 GiB                                     |
| OS            | Linux 6.14.0-37-generic (Ubuntu 24.04)     |
| Compiler      | GCC 13.3.0, `-O2`                          |
| OMP pinning   | `OMP_PROC_BIND=close OMP_PLACES=cores`     |
| Warmup runs   | 2                                          |
| Timed runs    | 100 (mean reported)                        |
| Kernel        | gaussian\_blur 3×3, `PAD_REPLICATE`        |

### Images

| Label         | File                          | Size       | Float size |
|---------------|-------------------------------|------------|------------|
| small         | `tmnt.jpg`               | 828×802    | ~2.5 MiB   |
| large         | `ironman.jpg`        | 3840×1600  | ~23 MiB    |

The small image fits in L3 cache (8 MiB); the large image exceeds it and is memory-bound.

## CSV format

```
mode,threads,mean_ms,speedup
seq,-,83.61,1.00
ROW,1,104.07,0.80
...
```

---

# Pipeline benchmark

Measures end-to-end batch throughput of the reader/worker/writer pipeline against a naive
sequential loop (decode → convolve → encode per image, no overlap).

## Build

```sh
make pipeline-bench   # from repo root
```

## Run

```sh
bash bench/run_pipeline.sh
```

Iterates over all four `(image, kernel)` combinations:

- small image (`tmnt.jpg`, 828×802) × {3×3, 11×11} kernel
- large image (`ironman.jpg`, 3840×1600) × {3×3, 11×11} kernel

For each, runs `naive` and `pipeline_w{1,2,4,8}`. Writer count auto-scales as
`max(2, W/4)`. Per-run sentinels: pipeline processes `REPEAT` images (default 16, the same
image repeated) and takes the mean over `RUNS` measured iterations (default 10) after
`WARMUP` discarded ones (default 2). Override via env vars:

```sh
RUNS=20 WARMUP=3 REPEAT=8 bash bench/run_pipeline.sh
```

Underlying binary flags (see `pipeline_bench -h`):

- `-B DIR -O DIR`     — input / output directories
- `-K N`              — generate a gaussian kernel of size N×N (overrides `-k`)
- `-n N`              — images per run (repeat image list N times)
- `-Q N`              — queue capacity (read\_q and write\_q both)
- `-W N`              — fix worker count (skip iteration over `1,2,4,…`)
- `-J N`              — fix writer count (default: `max(2, w/4)` per worker iteration)
- `-w N -r N`         — warmup / measured runs

## Plot

```sh
python3 bench/plot_pipeline.py
```

Reads `bench/results/pipeline_results.csv`, saves `bench/results/pipeline_bench.png` —
a 2×2 grid (`image` × `kernel`), each cell showing mean\_ms bars and speedup-vs-naive line
for `naive`, `W=1`, `W=2`.

## Results

![pipeline](results/pipeline_bench.png)

## CSV format

```
label,config,mean_ms,speedup
small_k3,naive,944.418,1.000
small_k3,pipeline_w1,727.713,1.2978
small_k3,pipeline_w2,720.768,1.3103
...
```

---

# GPU benchmark

Compares CPU (8-thread OpenMP), GPU naive, and GPU tiled (with `__local` memory)
on a single image, single channel (grayscale).

## Build

```sh
make gpu-bench
```

## Run

```sh
bash bench/run_gpu.sh
```

Iterates over four `(image, kernel)` combinations:

- `tmnt.jpg` (828×802)  ×  3×3
- `tmnt.jpg`            ×  11×11
- `ironman.jpg` (3840×1600) ×  3×3
- `ironman.jpg`         ×  11×11

For each: 3 warmup + 100 measured runs (mean). GPU calls have a 2 ms `usleep`
between them to keep the iGPU compositor responsive — without it back-to-back
launches can trigger a GPU hang on shared-memory iGPUs.

Underlying binary flags (`gpu_bench -h`):

- `-i FILE  -K N`       — input image, gaussian kernel size N×N
- `-j N`                — CPU threads (default: 8)
- `-w N  -r N`          — warmup / measured runs (default: 3 / 100)
- `-S US`               — pause between GPU calls (default: 2000 µs)
- `-L LABEL`            — CSV label

## Plot

```sh
python3 bench/plot_gpu.py
```

Reads `bench/results/gpu_bench.csv`, saves `bench/results/gpu_bench.png` —
a 2×2 grid showing mean\_ms with speedup-vs-CPU annotations.

## Results

![gpu](results/gpu_bench.png)

| Case             | CPU 8 thr | GPU naive       | GPU tiled        |
|------------------|----------:|----------------:|-----------------:|
| 828×802  × 3×3   | 2.79 ms   | 0.92 ms (3.0×)  | **0.80 ms (3.5×)**  |
| 828×802  × 11×11 | 20.12 ms  | 3.54 ms (5.7×)  | **1.33 ms (15.1×)** |
| 3840×1600 × 3×3  | 18.23 ms  | 8.99 ms (2.0×)  | **6.78 ms (2.7×)**  |
| 3840×1600 × 11×11 | 207.40 ms | 35.23 ms (5.9×) | **12.67 ms (16.4×)**|

GPU is faster than CPU in every case. Tiled (cooperative tile load into
`__local` memory) shines on large kernels: `2.7×` over naive for 11×11
(corresponds to the ~`ksize²/(TILE+2·khalf)²` reduction in global memory reads).
For 3×3 the win over naive is small because the tile-load overhead nearly
matches the savings.

Hardware: AMD Vega 8 iGPU (`gfx90c`), 8 CUs, 64 KiB local memory.

## CSV format

```
label,config,mean_ms,speedup
small_k3,cpu_par,2.793,1.0000
small_k3,gpu_naive,0.918,3.0420
small_k3,gpu_tiled,0.802,3.4810
...
```

