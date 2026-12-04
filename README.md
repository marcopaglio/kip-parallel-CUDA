# kip-parallel-CUDA

This project uses CUDA to apply 2D convolution filters to RGB images. It evaluates how GPU parallelization and memory layout affect convolution performance, alongside the [sequential C++ implementation](https://github.com/marcopaglio/kip-sequential) and the [OpenMP implementation](https://github.com/marcopaglio/kip-parallel-OpenMP).

- **Array of Structures (AoS)** stores the three RGB channels together for each pixel. [AoS source](AoS/)
- **Structure of Arrays (SoA)** stores each RGB channel in a separate array. [SoA source](SoA/)

The [Project report](Report.pdf) covers the convolution algorithm, CUDA optimizations, and experimental methodology.

## Requirements

- CMake 3.30 or later.
- NVIDIA CUDA Toolkit with a supported host compiler. Both C++ and CUDA are built in C++17 mode.
- An NVIDIA GPU and driver that support the configured CUDA target architecture, compute capability 8.6 (`sm_86`).
- Network access on initial configuration to fetch GoogleTest 1.16.0.

The two layouts have independent build configurations.

## Build and run

From the repository root, build and test SoA with the commands below. Replace `SoA` with `AoS` to build and test the other layout.

```sh
cmake -S SoA -B build/SoA -DCMAKE_BUILD_TYPE=Release
cmake --build build/SoA --config Release
ctest --test-dir build/SoA -C Release --output-on-failure
```

Run `kip_parallel_cuda_SoA_main` for the benchmark or `kip_parallel_cuda_SoA_profile` for a single profiling case. The AoS executables use `AoS` in the same names. Both read JPEGs from `images/input/` and save filtered images to `images/output/`. The benchmark also writes a timing CSV to the working directory.

## Results

The report benchmarks box blur in Release mode on an NVIDIA GeForce RTX 3050. The table shows selected results for the CUDA version with register tiling and pinned host memory. Times are mean wall-clock times per convolution, excluding image I/O. Speedups compare each CUDA layout with its corresponding sequential layout.

| Input resolution | Box blur kernel | AoS sequential (s) | AoS CUDA (s) | AoS speedup | SoA sequential (s) | SoA CUDA (s) | SoA speedup |
|------------------| --- | ---: |-------------:| ---: | ---: |-------------:| ---: |
| 4K               | 7 × 7 | 1.54 |         0.27 | 5.77× | 0.41 |         0.23 | 1.77× |
| 5K               | 13 × 13 | 7.68 |         0.21 | 37.41× | 2.36 |         0.13 | 17.87× |
| 6K               | 19 × 19 | 23.09 |         0.35 | 65.61× | 8.01 |         0.18 | 44.34× |
| 7K               | 25 × 25 | 54.31 |         0.63 | 85.77× | 20.05 |         0.24 | 82.68× |

AoS achieved the larger speedup from its slower sequential baseline, while SoA had lower CUDA runtimes across the tested configurations. On the largest workload, optimized SoA was 2.61× as fast as optimized AoS and reduced runtime by about 33% compared with the naïve CUDA SoA implementation. SoA with register tiling and pinned memory was the fastest configuration for every tested workload with a kernel of 13 × 13 or larger.
