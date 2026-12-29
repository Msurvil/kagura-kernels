# gguf-tensor-diff-inspector

Compare two little-endian GGUF v3 or Safetensors archives in any pairing. The C++20 library and CLI use only the standard library. Both are MIT licensed.

## Build and run

Use CMake 3.20 or newer and a C++20 compiler. The commands below use the workspace build scheduler. On a standalone machine, omit the `oss-build-slot` prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1

build-rel/gguf-tensor-diff-inspector reference.safetensors quantized.gguf
build-rel/gguf-tensor-diff-inspector a.gguf b.gguf --samples 8192 --seed 42 \
  --format json --max-rmse 0.02 --min-cosine 0.995 > diff.json
build-rel/gguf-tensor-diff-inspector a.safetensors b.safetensors \
  --samples all --strict --max-abs-err 0
```

For multi-configuration generators, select `--config Release` when building and `-C Release` when testing. Look in the configuration subdirectory for executables.

## Reading the result

Names match exactly. GGUF dimensions are reversed into outermost-first order. The report lists every tensor in name order as `Matched`, `OnlyInA`, `OnlyInB`, `ShapeMismatch`, or `DtypeChanged`. A shape difference takes precedence over a dtype change. Both equal-shape categories get numerical comparisons. The top ten include non-finite results first, then nonzero drift by descending RMSE, descending peak error and ascending name.

Markdown is the default. Use `--format json` for machine-readable results. Exit codes are **0** for pass, **1** for a failed comparison and **2** for invalid arguments, archive errors or I/O errors.

| Option | Failure condition |
|---|---|
| `--max-rmse X` | RMSE exceeds X |
| `--max-abs-err X` | Any sampled absolute error exceeds X |
| `--min-cosine X` | Cosine falls below X |
| `--min-sqnr X` | SQNR falls below X dB |
| `--strict` | Any status other than `Matched` |

By default topology changes are informational. Any numerical threshold also fails missing or shape-incompatible tensors. Non-finite samples always fail, with undefined metrics represented as JSON `null`.

## Sampling and metrics

The default budget is 4,096 values per tensor with seed 0. A smaller tensor is read in full. For larger tensors, the seed and tensor name select repeatable positions independent of directory order. Each equal-sized stratum (within one element) supplies up to 128 samples from a randomly placed window of up to 256 elements. A coprime stride visits distinct positions. Both archives use the same indices, with reads rounded to encoding block boundaries.

**Sampling can miss isolated changes.** Use `--samples all` for complete numerical coverage. Comparisons operate on decoded FP32 values, so two distinct bit patterns can have zero drift. Two fixed 2 KiB slice buffers keep payload workspace constant. Archive directories and the returned report scale with the number of tensors, names and dimensions.

For sampled vectors A and B, let E be the sum of squared differences and N the sample count. Compensated double-precision sums yield RMSE `sqrt(E/N)`, cosine `dot(A,B)/(norm(A)*norm(B))` and SQNR `10*log10(dot(A,A)/E)` in dB. Peak error is the largest absolute difference. Identical finite vectors, including empty vectors, have zero errors, cosine 1 and SQNR `+inf`. With one zero vector, cosine is 0. A zero reference with nonzero error gives SQNR `-inf`. JSON uses strings for infinities.

## Encodings

- Scalars include F64, F32, F16, BF16, signed and unsigned 8/16/32/64-bit integers, BOOL, F8_E4M3 (finite with NaN), F8_E5M2 and F8_E8M0.
- GGUF blocks include Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K through Q6_K, Q8_K and MXFP4 (type 39). MXFP4 stores an E8M0 scale and 16 bytes of E2M1 values, with the first 16 lanes in the low nibbles.
- MXFP8 uses a documented extension with one E8M0 scale followed by 32 E4M3 finite-with-NaN bytes. Its GGUF type tag is `0x3846584d` (`MXF8` in file order). Safetensors accepts `MXFP8`, `MXFP8_E4M3` and the other block names above as extension dtype strings. Ordinary `F8_E4M3` has no shared scale.

Unknown encodings, partial block rows, duplicate tensor names, invalid ranges and overlapping data are rejected. Limits include 1,000,000 tensors, 1 MiB per parsed string, a 100 MB Safetensors header, rank 64 for Safetensors and ranks 1–4 for GGUF.

## Library

Link the CMake target `ggdiff`. Each archive owns a seekable stream. Use separate handles for concurrent reads.

```cpp
#include <ggdiff/report.hpp>
#include <iostream>

int main() {
    ggdiff::Archive a("reference.safetensors"), b("quantized.gguf");
    ggdiff::Options options;
    options.thresholds.min_sqnr_db = 25;
    auto report = ggdiff::compare(a, b, options);
    ggdiff::write_json(std::cout, report);
    return report.passed() ? 0 : 1;
}
```

Use `ggdiff::compare_tensor` with entries from `Archive::tensors()` for allocation-free sampling after loading the directories. Invalid inputs and I/O failures throw exceptions.

## Verification

```sh
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DGGDIFF_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
build-rel/tensor_diff_bench
build-rel/tensor_diff_bench --sparse
```

The ten tests cover both readers, all topology states, decoding and metric parity, deterministic sampling, a single flipped sign bit, zero hot-path allocations, reporting, CLI behavior and file boundaries. The combined sanitizer option uses GCC or Clang.

### Release measurements

Measured on Linux with GCC 13, comparing 64 BF16 Safetensors weights against Q8_0 GGUF weights. Each row reports the median of 15 comparisons after one warmup with seed 123. Timing includes opening both files, parsing headers, sampling, computing metrics and ranking tensors. File generation and text formatting are excluded.

| Combined payload | Samples per tensor | Encoded bytes read | Median ms | Sampled MB/s |
|---|---:|---:|---:|---:|
| 196 MiB dense | 1,024 | 418,102 | 2.398 | 174.389 |
| 196 MiB dense | 4,096 | 1,673,496 | 10.518 | 159.112 |
| 3,136 MiB sparse | 1,024 | 418,238 | 2.361 | 177.134 |
| 3,136 MiB sparse | 4,096 | 1,672,782 | 10.618 | 157.542 |

The dense case shifts five tensors by 0.125. The sparse case uses zero-filled files to exercise large offsets. Sampled MB/s counts requested encoded slice bytes from both files, including block rounding, in decimal MB per second. Cache state, read-ahead and storage latency affect results. Sparse files may occupy their full logical size on some filesystems.
