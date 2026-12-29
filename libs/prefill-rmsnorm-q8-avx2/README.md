# prefill-rmsnorm-q8-avx2

A dependency-free C++20 kernel for x86-64 prefill. It accepts FP32 or BF16
activations and shared FP32 weights. Each row has one AVX2/FMA reduction to
find the inverse RMS, then **one fused pass** that normalizes, weights and
quantizes 32 values at a time. Only the final blocks are written. At width
5120 this removes a 20 KiB FP32 write and a 20 KiB reread per row.

## Build and run

Use CMake 3.21+ with GCC or Clang on Linux, or MSVC 19.44 on Windows.

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
cmake --build build-rel --config Release -j1
ctest --test-dir build-rel -C Release --output-on-failure -j1
./build-rel/rmsnorm_q8_bench
```

With a multi-config generator the executable is under `build-rel/Release/`.
For ASan and UBSan on Linux, configure a separate `build-asan` directory with
`-DCMAKE_BUILD_TYPE=RelWithDebInfo -DRMSNORM_Q8_SANITIZE=ON`, then build and run CTest there.

## API

Use `add_subdirectory` and link the `rmsnorm_q8` target. The library allocates
no heap storage. The caller owns all buffers.

```cpp
#include <rmsnorm_q8/rmsnorm_q8.hpp>
#include <vector>

int main() {
    namespace rq = rmsnorm_q8;
    constexpr rq::Shape shape{16, 5120, 1e-5f};
    constexpr auto count = shape.rows * shape.width;
    std::vector<float> x(count, 0.5f), gamma(shape.width, 1.0f);
    std::vector<rq::Block> blocks(count / rq::block_size);
    auto status = rq::fused_avx2(shape, x, gamma, blocks);
    if (status == rq::Status::unsupported_cpu) {
        status = rq::reference(shape, x, gamma, blocks);
    }
    return status == rq::Status::ok ? 0 : 1;
}
```

- Use contiguous row-major buffers, 1–512 rows and a positive width divisible by 32. For BF16 use `BFloat16{bits}` or `BFloat16::from_float(x)`. Writable spans must be disjoint from every other span. No special vector alignment is needed.
- Provide finite inputs and weights, finite nonnegative epsilon, round-to-nearest-even and gradual underflow. Shape, epsilon and capacities are checked before writing. Both SIMD entry points check AVX2 and FMA support.
- Block `t * (width / 32) + b` holds 32 signed bytes in input order, a float scale and a signed 32-bit sum (40 bytes total). Decode with `scale * q[i]`. For a dot product with the other operand biased by +128, subtract `128 * sum` before applying scales.
- `unfused_avx2(shape, x, gamma, blocks, workspace)` writes the full normalized batch to a caller-supplied span of `rows * width` floats before quantizing it.

## Numerics

The scalar reference computes `1 / sqrt(mean(x²) + epsilon)` and the weighted
products in FP64, then saturates to finite FP32. SIMD accumulates in FP64 so
even the largest finite FP32 values can be squared safely. It uses FP32
products within safe exponent bounds and FP64 otherwise. A zero row yields
zero blocks even with zero epsilon.

Each nonzero block uses `scale = max(abs(y)) / 127`, floored at the least
positive FP32 subnormal. Divide by the stored scale, round ties to even and
clamp to [−127, 127]. A zero block has scale, codes and sum all zero.

The ten tests include lane order, signed sums, BF16 conversions, extrema,
buffer bounds, allocation counting and deterministic parity. On the seeded
FP32 and BF16 cases the minimum cosine between dequantized SIMD and reference
rows was 0.99999994 (required ≥ 0.9999). Maximum code difference was 1 LSB.
Fused and unfused blocks matched byte for byte.

## Benchmark

Single thread, width 5120, Linux x86-64, Ryzen 7 5800X, GCC 13.3 Release,
pinned with `taskset -c 2`. The benchmark uses a fixed seed, one warm-up
sweep and the median of seven timed sweeps with rotating method order.
Each sweep streams 5120 rows through distinct batches and workspace slices.
The alternative `--hot` mode reuses one batch and workspace. On this host
that mode gave 0.98–1.03× speedup over unfused AVX2.

Each timing cell below gives **µs/row and logical GB/s**. Speedups divide
baseline time by fused time.

| Input | T | Fused AVX2 | Unfused AVX2 | Scalar | vs unfused | vs scalar |
|:------|--:|-----------:|-------------:|-------:|-----------:|----------:|
| FP32 | 1   | 2.491 / 27.23 | 3.210 / 33.90 | 21.003 / 3.23 | 1.29× | 8.43× |
| FP32 | 16  | 2.285 / 29.69 | 3.083 / 35.30 | 18.180 / 3.73 | 1.35× | 7.96× |
| FP32 | 64  | 2.319 / 29.25 | 3.118 / 34.89 | 18.187 / 3.73 | 1.34× | 7.84× |
| FP32 | 256 | 2.289 / 29.64 | 3.189 / 34.11 | 18.178 / 3.73 | 1.39× | 7.94× |
| BF16 | 1   | 2.042 / 23.19 | 2.667 / 33.11 | 18.512 / 2.56 | 1.31× | 9.07× |
| BF16 | 16  | 2.047 / 23.14 | 2.743 / 32.20 | 18.524 / 2.56 | 1.34× | 9.05× |
| BF16 | 64  | 2.041 / 23.20 | 2.729 / 32.37 | 18.492 / 2.56 | 1.34× | 9.06× |
| BF16 | 256 | 2.042 / 23.19 | 2.811 / 31.42 | 18.493 / 2.56 | 1.38× | 9.06× |

Logical GB/s counts two activation reads, one weight read and one block
write per 32 values, plus 8 bytes per element for the unfused workspace.
This extra traffic increases the baseline's GB/s numerator. Fusion removes
10 MiB per 256-row batch at this width. Cache hits and write allocation
affect physical DRAM traffic. The host exposed no memory-controller
counters, so physical DDR5 bandwidth remains unmeasured.

## License

[MIT](LICENSE)
