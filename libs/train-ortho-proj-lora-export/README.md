# train-ortho-proj-lora-export

A standalone MIT C++20 library for turning an orthogonal weight projection into a GGUF v3 LoRA adapter. It uses only the standard library.

Given row-major `W[out, in]` and `U[in, k]` with orthonormal columns, the factors are

```text
A[k, in]  = Uᵀ
B[out, k] = -scale · W U
W' x      = W x + (alpha / k) · B (A x)
```

Set `alpha = k` for exactly the requested algebraic update. Factorization takes O(out · in · k) time and stores k · (in + out) floats. It never forms a dense update. Dot products accumulate in double and round to FP32. Absolute error depends on input magnitudes and conditioning.

## Build and test

Link the CMake target `ortho_lora`. The commands below use the workspace's `oss-build-slot` scheduler. Omit that prefix on machines without it.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/lora_export_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DORTHO_LORA_SANITIZE=ON -DORTHO_LORA_BUILD_BENCH=OFF
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

Use GCC or Clang for the combined sanitizers on Linux. For a multi-configuration Windows build, pass `--config Release` to the build and `-C Release` to CTest.

## Example

```cpp
#include <ortho_lora/gguf.hpp>
#include <array>
#include <cstring>

int main() {
    using namespace ortho_lora;
    constexpr Shape shape{3, 2, 2};  // in, out, rank
    std::array<float, 6> w{1, 2, 3, 4, 5, 6};
    const std::array<float, 6> u{0.6f, 0, 0.8f, 0, 0, 1};
    Adapter adapter{"llama", static_cast<float>(shape.rank), {}};
    adapter.layers.push_back(factorize("blk.0.attn_q.weight", shape, w, u, 0.75f));
    write_gguf("projection.gguf", adapter);
    auto loaded = read_gguf("projection.gguf");

    std::array<float, 6> backup{};
    WeightEdit edit(loaded.layers.front(), w, backup);
    edit.apply(loaded.alpha);
    // Use the edited weights here.
    edit.apply(-loaded.alpha);
    return std::memcmp(w.data(), backup.data(), w.size() * sizeof(float)) != 0;
}
```

- `factorize_into` accepts preallocated A and B. Supply finite inputs with positive dimensions and `k <= in`. The caller supplies the basis. The library does not reorthogonalize it.
- `matvec(layer, alpha, w, x, y, work)` computes the adapted output with `k` doubles of scratch space. It leaves W untouched. Output buffers must be disjoint from inputs. Both functions and `WeightEdit` allocate no heap memory on successful calls.
- **Bitwise reversal** requires the original bits because an FP32 addition can discard them. `WeightEdit` snapshots W in caller-owned storage, renders from that snapshot using cumulative alpha, and restores its bytes when alpha returns to zero. Keep the layer and both buffers alive and unchanged by other code. The GGUF file contains factors only. Undo must use the same edit session.
- `merge(left, right)` adds effective updates and `diff(left, right)` subtracts the right update. They match base tensor names, concatenate shared ranks, and rescale B for each layer, including unmatched layers. Results use FP32, lexicographic layer order and the largest output rank as global alpha. Architectures and shared matrix dimensions must agree.

## GGUF interchange

`encode_gguf` and `decode_gguf` operate on bytes. The file wrappers buffer one complete encoding. The little-endian v3 writer sets `general.architecture`, `general.type=adapter`, `adapter.type=lora`, `adapter.lora.alpha` and `general.alignment`. The default alignment is 32 bytes. Names include the base weight name and `.lora_a` or `.lora_b` within 64 bytes. Dimensions are stored fastest first, with A as `[in, k]` and B as `[k, out]`.

New factors default to FP32. Use `auto report = write_gguf(path, adapter, {Precision::bf16});` or select `Precision::fp16`. Conversion rounds to nearest with ties to even. Each tensor report includes element count, changed count, maximum absolute error and RMSE against the FP32 factors. Imports expand values to FP32 and retain per-tensor storage types for re-export.

The reader requires matching rank-two pairs, finite values, aligned nonoverlapping ranges and complete final padding. It skips additional metadata. Invalid input throws `std::invalid_argument`, arithmetic or conversion overflow throws `std::overflow_error`, and file errors throw `std::runtime_error`.

## Measured Release benchmark

Linux x86-64, GCC 13.3, one thread, 40 distinct 4096 × 4096 weight matrices, rank 8, FP32 factors and 32-byte alignment.

| Measurement | Result |
| --- | ---: |
| Total factorization | 1,454.809 ms |
| Median file write | 39.981 ms |
| Write throughput | 0.262 GB/s |
| File size | 10,491,328 bytes |
| First-layer output L2 error | 5.279 × 10⁻⁷ |

The benchmark uses fixed seeds and reuses a single weight buffer. Factorization includes factor allocation and excludes input generation and verification. Writes include encoding, opening, writing and closing the file. The median covers five writes after one warmup, with filesystem caching enabled. The benchmark checks the first layer against a direct projection at a 1e-5 tolerance and verifies every reloaded FP32 factor byte.
