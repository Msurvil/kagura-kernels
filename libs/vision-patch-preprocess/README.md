# vision-patch-preprocess

A zero-dependency C++20 static library for VLM image preprocessing, released under the [MIT license](LICENSE). It accepts packed or strided RGB8 images and writes normalized FP32 or IEEE FP16 tensors into caller-owned memory.

## Build and verify

Use CMake 3.21+ and a C++20 compiler. From a parent CMake project, use `add_subdirectory(vision-patch-preprocess)` and link `vision_patch::preprocess`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j2
ctest --test-dir build -C Release -j2 --output-on-failure
./build/bench_vision_prep

# GCC or Clang, separate sanitizer build
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DVISION_PATCH_SANITIZE=ON
cmake --build build-san -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-san -j2 --output-on-failure
```

On x86, only the SIMD translation unit uses AVX2 and FMA flags (`/arch:AVX2` for MSVC). Auto dispatch checks CPUID and OS support for YMM registers. Other targets use scalar kernels. Set `-DVISION_PATCH_SIMD=OFF` for a scalar-only build. Forcing an unavailable backend returns `Status::UnsupportedBackend`.

## Resize and pack

Allocate once and reuse the buffers. The example produces 1,024 tokens with 588 floats each. Replace the normalization constants with the values for your model.

```cpp
#include <vision_patch/preprocess.hpp>
#include <vector>

using namespace vision_patch;

struct Pipeline {
    std::vector<std::uint8_t> rgb = std::vector<std::uint8_t>(448 * 448 * 3);
    std::vector<ResizeBlock> rows = std::vector<ResizeBlock>(resize_scratch_blocks(448));
    std::vector<float> tokens = std::vector<float>(448 * 448 * 3);

    Status run(Image input) {
        constexpr Size size{448, 448};
        constexpr Normalization norm{{0.485f, 0.456f, 0.406f}, {0.229f, 0.224f, 0.225f}};
        auto s = resize_rgb_u8(input, {rgb, size}, Filter::Bicubic, rows);
        if (s != Status::Ok) return s;
        return rgb_u8_to_patches_f32_norm({rgb, size}, tokens, {14, 14}, norm);
    }
};
```

- `Image{bytes, {width, height}, stride}` takes a byte stride, defaulting to `3 * width`. Width and height must be positive and the RGB row length must fit an `int`. Input, output and scratch must be disjoint. No alignment or guard bytes are required.
- Bilinear and Catmull–Rom bicubic (`a = -0.5`) use half-pixel centers and clamp each tap to the edge. Up to four horizontal FP32 rows are cached. The vertical pass rounds once, ties up, and saturates to RGB8. Use standard floating-point settings for bitwise backend parity.
- Each packer computes `(x / 255.0f - mean[c]) / stddev[c]` and writes exactly `3 * width * height` elements. Means must be finite and standard deviations finite and positive.
- `rgb_u8_to_nchw_f32_norm` writes contiguous R, G, B planes. Patch packers write raster-order tokens with `[y][x][RGB]` inside each patch. Patch dimensions must divide the image dimensions. Both layouts have `_f16_norm` variants that write binary16 bits into `std::uint16_t`, rounding ties to even.

## Dynamic tiling

1. Call `plan_grid(input.size, 448, 12)` for up to 12 square tiles. Invalid inputs produce a zero grid.
2. Allocate an RGB8 image of `grid.canvas` and scratch for `grid.content.width`. Call `resize_grid_rgb_u8(input, canvas, grid, filter, scratch)` to center the resized image with black padding.
3. Pass `grid_tile({canvas.data, canvas.size, canvas.stride}, grid, row, col)` to any packer. Tile views borrow the canvas, with zero-based row and column indices.

The planner maximizes the occupied fraction before pixel rounding, `min(w * rows, h * cols) / max(w * rows, h * cols)`. Ties favor more retained source pixels, then fewer tiles, then fewer rows. Testing the two neighbors of each ideal aspect match takes O(√max_tiles) candidates. For a 1920×1080 input, 448-pixel tiles and a budget of 12, the result is 2 rows × 4 columns with 1593×896 content.

## Measured performance

GCC 13.3, Release `-O3`, AMD Ryzen 7 5800X, one thread. Median of 51 runs after five warm-ups, reusing all buffers. Each run resizes 1920×1080 to 448×448 and normalizes directly into 14×14 FP32 patches. Throughput uses the indicated image size.

| Backend | Resize | ms/image | Input MPixels/s | Output MPixels/s |
|---|---|---:|---:|---:|
| Scalar | Bilinear | 5.638 | 367.8 | 35.6 |
| AVX2/FMA | Bilinear | 0.715 | 2900.0 | 280.7 |
| Scalar | Bicubic | 15.489 | 133.9 | 13.0 |
| AVX2/FMA | Bicubic | 1.362 | 1523.0 | 147.4 |
