# deterministic-fp-verify-harness

Compare two runs of the same model on different devices or at different precisions. The C++20 library and CLI use the standard library and CPU intrinsics. No model runtime or external dependencies are required. Licensed under [MIT](LICENSE).

## Build and run

Use CMake 3.20 or newer and a C++20 compiler.

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release -j1
ctest --test-dir build/release --output-on-failure
build/release/bench_fp_verify
build/release/fp_verify --backend auto reference.fpvd candidate.fpvd > report.json
```

For Visual Studio, configure with `-A x64`, build with `--config Release`, and pass `-C Release` to CTest. Executables are under `build/release/Release`.

The optional `--backend auto|scalar|avx2` defaults to `auto`. On x86-64, runtime CPU and OS checks select AVX2 with FMA when available. Only the SIMD translation unit uses `-mavx2 -mfma` or `/arch:AVX2`. Configure with `-DFPVERIFY_ENABLE_AVX2=OFF` for a scalar-only build. An unavailable forced backend, malformed input, mismatched records or non-finite values produce an error on stderr and a nonzero exit status. A successful comparison returns zero regardless of drift.

## Capture matching records

Link the `fpverify` target and include `<fpverify/harness.hpp>`. Capture the same positions, features and vocabulary order on both devices. This example writes one activation vector and the logits for one token.

```cpp
#include <fpverify/harness.hpp>
#include <fstream>

void capture(const char* path, fpverify::Precision precision,
             fpverify::Values hidden, fpverify::Values logits) {
    std::ofstream output(path, std::ios::binary);
    fpverify::DumpWriter writer(output, precision, 2);
    writer.write(39, fpverify::Kind::Activation, hidden);
    writer.write(39, fpverify::Kind::Logits, logits);
    writer.finish();
}
```

`Values` is a span of const floats. The writer rounds FP16 and BF16 to nearest with ties to even. The reader widens to FP32. The verifier streams paired records and retains their metrics, using memory proportional to the largest record plus the number of records.

### FPVD version 1

All multibyte fields are little-endian. Each file contains one header and exactly the stated number of records. Each record header is immediately followed by its payload.

| Block | Fields in wire order |
| --- | --- |
| File header (12 bytes) | ASCII `FPVD`, version u8 (1), precision u8 (1 FP32, 2 FP16, 3 BF16), zero u16, record count u32 |
| Record header (12 bytes) | Layer ID u32, kind u8 (1 activation, 2 logits), three zero bytes, element count u32 |
| Payload | Contiguous FP32, IEEE binary16 or bfloat16 values, without padding |

Counts must be positive. Records must increase strictly by (layer ID, kind). Corresponding IDs, kinds and widths must match across the two files.

## Interpret the report

JSON identifies the selected backend, both input precisions, `first_flip_layer` and an ordered `records` array. Each record includes the following results.

- `cosine`, `rmse` and `max_abs` compare raw values. Two zero vectors have cosine 1. A single zero vector gives 0.
- `kl_pq` is KL(P‖Q) in nats, with the first dump as P. `js` is Jensen–Shannon divergence with equal weights. Both use softmax across **every element** of each record, including activations. Shifted log probabilities preserve finite log ratios when exponentials underflow.
- `top1_overlap` is 0 or 1. `top5_overlap` is the intersection size divided by min(5, width). Ties favor lower zero-based indices. Each side reports `argmax`, ordered `top5`, winner-to-runner-up `margin` and `tied`. A singleton has zero margin and no tie.
- `first_flip_layer` is the earliest layer ID with different argmax indices in either record kind, or `null` if all agree.

For direct comparisons use `vector_metrics(p, q, backend)` and `logit_metrics(p, q, backend)` from `<fpverify/metrics.hpp>`. Both accumulate in FP64. The AVX2 path keeps four parallel sums per reduction, uses a range-reduced exponential and evaluates the JS logarithm with a bounded series. Floating-point reduction order and FMA can change low bits between backends. Use the same backend and default IEEE rounding for repeatable runs.

## Validation

```sh
cmake -S . -B build/sanitize -DCMAKE_BUILD_TYPE=Debug -DFPVERIFY_SANITIZE=ON
cmake --build build/sanitize -j1
ctest --test-dir build/sanitize --output-on-failure
```

The sanitizer option enables ASan and UBSan on GCC or Clang. The benchmark reports median time per workload over nine batches, alternating backend order. Effective GB/s counts both FP32 inputs once, even for multipass logits. Speedup is scalar time divided by AVX2 time. Data generation, warmup, parity checks and file I/O are outside the timed sections.
