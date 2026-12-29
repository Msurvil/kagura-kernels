# train-cpu-offload-adamw-8bit

MIT-licensed C++20 AdamW for host-resident parameters and gradients. The library uses the standard library and CPU threads. It dispatches to AVX2/FMA at runtime on supported x86 CPUs and provides a scalar fallback and a separate FP32 reference.

## Use

Link the CMake target `adamw8` and include `<adamw8/adamw.hpp>`. Keep one optimizer alive per tensor.

```cpp
#include <adamw8/adamw.hpp>
#include <vector>

int main() {
    std::vector<float> weights(65536, 0.5f), gradients(65536, 0.01f);
    adamw8::Config config;
    config.block_size = 2048;  // 256 or 2048
    config.threads = 4;        // includes the caller
    config.adam.learning_rate = 1e-3f;
    config.adam.max_grad_norm = 1.0f;
    adamw8::AdamW8 optimizer(weights.size(), config);
    optimizer.step(weights, gradients);
}
```

Pass equal-length, non-overlapping host spans. Supply finite values with representable FP32 intermediates. The caller handles any device transfers. Each synchronous call uses persistent workers, contiguous ranges of blocks and fixed stack scratch. Valid steps allocate no heap memory. Serialize calls on the same instance. An empty tensor skips the update and step counter.

- `Options` controls learning rate, both betas, epsilon, decoupled weight decay and global L2 gradient clipping. A zero norm limit disables clipping. Bias correction starts at step one. The update uses the new FP32 moments before rounding them for storage.
- For BF16 weights, pass a span of `adamw8::BFloat16` and FP32 gradients. The default rounds to nearest even. Set `config.rounding = adamw8::Rounding::stochastic` and choose `config.seed` for reproducible stochastic rounding by step and index.
- `AdamW32(count, config.adam)` keeps FP32 moments. `optimizer.moments()` exposes `scales(block)`, `state_bytes()` and `load(m, v)`. A standalone `Moments` also supports `store(m, v)` with nearest rounding.

## Quantization and memory

Each block stores the exact FP32 maximum of `abs(m)` and of non-negative `v`. The default `Mapping::power` reconstructs normalized signed codes as `u * abs(u)` and unsigned codes as `u^4`, then multiplies by the respective maximum. `Mapping::linear` uses `u` for both. `Mapping::dynamic` chooses each exponent independently per block and step, using the power curve when a nonzero value falls in its finer range near zero. The two scale sign bits record those choices.

During training, deterministic stochastic rounding on the code grid lets slowly changing moments move between levels. Positive variances have a minimum code of one. The rounding sequence is independent of thread scheduling.

**Moment storage is exactly 2N bytes including scales for N ≥ 64**, compared with 8N for FP32. Each moment packs its first 64 byte codes into 60 bytes using 181 levels. Two codes fit in 15 bits, freeing four bytes for the scale. Remaining codes use 255 signed or 256 unsigned levels. A final block shorter than 64 borrows four bytes per moment from a second packed group in the preceding block. A standalone tensor of 1–63 elements uses 2N + 8 bytes. Empty state uses zero bytes. These counts cover the moment buffers and exclude weights, gradients, object metadata and worker stacks.

## Build and verify

Use CMake 3.21+ and a C++20 compiler. The commands use the workspace build scheduler `oss-build-slot`. Omit that prefix on standalone systems. On multi-configuration generators, select Release with `--config Release` for builds and `-C Release` for tests. Set `-DADAMW8_AVX2=OFF` to build only the scalar path.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/test_convergence
./build-rel/adamw8_bench 4 7

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DADAMW8_SANITIZE=ON -DADAMW8_BUILD_BENCH=OFF
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

Eight tests cover packing, adaptive maps, the FP32 equations, boundaries, backend and thread parity, BF16 rounding, heap allocations and convergence. The combined ASan/UBSan option requires GCC or Clang.

## Measured results

Linux x86-64, Ryzen 7 5800X with four logical CPUs available, GCC 13.3 Release, AVX2/FMA, default power map. Each optimizer recomputed gradients from its own weights. The convergence test requires the absolute difference in final losses divided by FP32 final loss to stay below 1% on each workload.

| Workload | Block | Steps | FP32 loss | 8-bit loss | Gap |
|---|---:|---:|---:|---:|---:|
| Quadratic | 256 | 100 | 0.115946619 | 0.115870233 | 0.0659% |
| Quadratic | 2048 | 100 | 0.115946619 | 0.115865313 | 0.0701% |
| Linear regression | 256 | 50 | 2.35345007 | 2.34905946 | 0.1866% |
| Rosenbrock | 256 | 2500 | 0.008814518 | 0.008803484 | 0.1252% |

The benchmark uses 67,108,864 FP32 weights and fixed, seeded gradients. It reports median step time after two warmups and seven timed steps. The two arguments select parallel threads and timed steps. The moments occupied 128 MiB versus 512 MiB for FP32. Effective bandwidth counts 16 bytes per parameter for the gradient read and the weight and moment reads and writes. It excludes cache effects and scratch traffic.

| Block | Threads | Median ms | Mparams/s | GB/s |
|---:|---:|---:|---:|---:|
| 256 | 1 | 153.950 | 435.91 | 6.975 |
| 256 | 4 | 42.235 | 1588.93 | 25.423 |
| 2048 | 1 | 104.195 | 644.07 | 10.305 |
| 2048 | 4 | 34.095 | 1968.30 | 31.493 |
