# vision-patch-norm-avx2

A standalone MIT-licensed C++20 library for turning strided RGB8 images into FP32 or BF16 vision-encoder inputs. It resizes each region of interest (ROI), normalizes RGB channels, and writes CHW planes or a grid of patches directly into the caller's buffer. The library has no external dependencies.

## Using the library

Link the CMake target `vision_patch_norm`. This example takes a 1920×1080 frame and produces two adjacent tiles in a single call. The caller can keep both vectors for subsequent frames.

```cpp
#include <vision_patch_norm/preprocess.hpp>
#include <array>
#include <vector>

namespace vpn = vision_patch_norm;

vpn::Status encode(std::span<const std::uint8_t> pixels,
                   std::vector<float>& output, std::vector<std::byte>& scratch) {
    const vpn::Image image{pixels, 1920, 1080, 1920 * 3};
    const std::array tiles{vpn::Roi{0, 0, 960, 1080}, vpn::Roi{960, 0, 960, 1080}};
    const vpn::Options options{448, 448, 14, vpn::Filter::bicubic,
                               {0.481f, 0.458f, 0.408f}, {0.269f, 0.261f, 0.276f}};
    const auto need = vpn::requirements(image, tiles, options);
    if (need.status != vpn::Status::ok) {
        return need.status;
    }
    output.resize(need.elements);
    scratch.resize(need.workspace_bytes);
    return vpn::preprocess(image, tiles, options, output, scratch);
}
```

- Set `patch_size = 0` for contiguous `[tile, 3, H, W]`. A positive `P` must divide both output dimensions and gives `[tile, H/P, W/P, 3, P, P]`. The last index varies fastest. The example yields `[2, 32, 32, 3, 14, 14]`.
- Use `std::vector<vpn::BFloat16>` for native-endian 16-bit BF16 output. `to_bfloat16` rounds FP32 to nearest with ties to even. `to_float` widens the bits exactly.
- Supply a nonempty batch of in-bounds rectangles in output order. ROIs may overlap. Row stride is in bytes, at least `3 * image.width`. The final row can omit padding. Means must be finite and standard deviations finite and positive.
- Both library calls are allocation-free. Scratch holds one vertically filtered RGB row, horizontal filter tables and a single vertical filter window. It accommodates the largest ROI dimensions and accepts any byte alignment. Keep output and scratch separate from each other and all inputs. Concurrent calls need separate writable buffers.
- Validation covers the whole batch before writing output. `Backend::automatic` uses AVX2 with FMA when compiled and available. Pass `Backend::scalar` for the reference or `Backend::avx2` to require SIMD and receive `Status::unsupported_backend` if unavailable.

## Sampling and precision

For each axis, let `s = ROI length / output length`. Pixel `i` maps to `(i + 0.5) * s - 0.5` within the ROI. The triangular or Catmull–Rom kernel (cubic parameter −0.5) uses distances divided by `max(1, s)` for antialiasing. Each out-of-range tap contributes to the nearest edge pixel of that ROI. The weights are normalized per output position.

Both paths accumulate in FP64 using fused multiply-add on differences from the first sample. This preserves constant colors. They clamp to [0, 255] after both axes, compute `(x / 255.0 - mean[c]) / stddev[c]` in FP64 and round to FP32 before optional BF16 conversion. Use the default round-to-nearest floating-point environment with gradual underflow.

## Build and check

Use CMake 3.20 or newer with a C++20 compiler. The commands below use this workspace's build wrapper. Omit the `oss-build-slot` prefix on a standalone machine.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/vision_preproc_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=RelWithDebInfo -DVPN_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For MSVC 19.44 multi-configuration builds, add `--config Release` when building and `-C Release` when testing. Only the SIMD translation unit requires AVX2 flags. Set `VPN_ENABLE_AVX2=OFF` for a scalar-only build or `VPN_BUILD_BENCHMARK=OFF` to omit the benchmark. The sanitizer option enables ASan and UBSan on GCC or Clang.

The nine tests cover an independent 2D convolution, edge replication, patch order, BF16 rounding, isolated versus batched crops, deterministic odd and prime dimensions, 4K processing, buffer validation and allocation counting. The parity tests require FP32 maximum absolute error ≤ 1e-5 and exact BF16 bits against the scalar result.

## Measured results

Linux x86-64, Ryzen 7 5800X, GCC 13.3 Release, single thread. The benchmark splits a deterministic RGB8 frame into three columns and two rows, resizing each ROI to 448×448 with 14×14 patches. Each time is the median of seven calls per backend after one warm-up, alternating the order. It includes filter setup and output writes, excluding input generation and buffer allocation. Mpixels/s counts source pixels. The scalar reference uses hardware scalar FMA on this host.

| Input | Filter | Type | Scalar ms/image | Scalar Mpixels/s | AVX2 ms/image | AVX2 Mpixels/s | Speedup |
|---|---|---|---:|---:|---:|---:|---:|
| 1920×1080 | Bilinear | FP32 | 16.043 | 129.3 | 5.620 | 369.0 | 2.85× |
| 1920×1080 | Bilinear | BF16 | 17.907 | 115.8 | 6.038 | 343.4 | 2.97× |
| 1920×1080 | Bicubic | FP32 | 23.715 | 87.4 | 7.873 | 263.4 | 3.01× |
| 1920×1080 | Bicubic | BF16 | 25.034 | 82.8 | 8.157 | 254.2 | 3.07× |
| 3840×2160 | Bilinear | FP32 | 33.866 | 244.9 | 10.514 | 788.9 | 3.22× |
| 3840×2160 | Bilinear | BF16 | 35.446 | 234.0 | 10.724 | 773.5 | 3.31× |
| 3840×2160 | Bicubic | FP32 | 63.300 | 131.0 | 18.787 | 441.5 | 3.37× |
| 3840×2160 | Bicubic | BF16 | 65.911 | 125.8 | 19.417 | 427.2 | 3.39× |

All nine tests passed in GCC Release, Clang 18.1 ASan/UBSan and GCC scalar-only builds. Release AVX2 had zero measured FP32 maximum absolute error and exact BF16 agreement with the scalar reference in the deterministic parity tests, including whole-frame and six-tile 4K inputs.
