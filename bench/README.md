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
