# kld-distill-topk-teacher-store

A zero-dependency C++20 library for streaming Top-64 teacher archives and computing
KL loss and student gradients. MIT licensed. At 131,072 labels, one million
positions occupy 392 MB including checksums, about **1,337× smaller** than FP32 logits.

## Build and verify

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build -j1 --output-on-failure
./build/bench_distill_store --million

cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DKLD_SANITIZE=ON
cmake --build build-san -j1
ctest --test-dir build-san -j1 --output-on-failure
```

For MSVC use `cmake -S . -B build -A x64`, build with `--config Release -j1`,
and pass `-C Release` to CTest. The combined sanitizer build uses GCC or Clang.
Only the vector translation unit uses `-mavx2 -mfma` or `/arch:AVX2`. Runtime
dispatch checks AVX2, FMA and OS support. Use `-DKLD_ENABLE_AVX2=OFF` for a
portable scalar build. Forcing an unavailable backend throws.

The benchmark defaults to 100,000 rows. It times validated I/O of preselected
records using the filesystem cache, then reports median microseconds for
eight rows of KL and gradients. The scalar kernel uses `std::fma` for bitwise
parity, so timings depend on the platform's math library.

## Use

Link `kld_store` and include [the public header](include/kld/store.hpp).

```cpp
#include <kld/store.hpp>

double example(std::span<const float> teacher, std::span<const float> student,
               std::span<double> gradient) {
    const auto vocab = static_cast<std::uint32_t>(teacher.size());
    kld::Writer writer("teacher.kld", vocab);
    writer.append(kld::make_record(teacher));
    writer.finish();

    kld::Reader reader("teacher.kld");
    auto batch = reader.slice(0, 1);
    return kld::distill_batch(batch, reader.vocab(), student, gradient,
                              {.temperature = 2.0, .tail = kld::Tail::Lumped});
}
```

Use matching vocabularies of at least 64 labels. Inputs must be finite and retained
teacher logits must round to finite binary16. The writer truncates its path.
Call `finish()` to commit the header. A reader caches one shard of an immutable
file. Use separate readers for concurrent access. `at`, `slice` and `read` locate
the first shard in O(1) and check each touched shard. `verify_all()` scans the file.

## Format and conservation

All fields are little-endian. The 48-byte header contains the eight bytes
`KLD64LE1`, six uint32 fields (version 1, header bytes, record bytes, vocabulary,
shard capacity, K), a uint64 row count, a reserved zero uint32 and a CRC32C
of the first 44 bytes. Each shard holds up to 1,024 records by default
(configurable from 1 to 65,536), followed by a uint32 CRC32C of its payload.

Each 392-byte row stores 64 interleaved uint32 IDs and binary16 logits, then
the original FP32 full log-sum-exp `L` and FP32 residual `r`. For decoded logits
`h`, the canonical residual is `max(0, 1 - sum(exp(h - L)))`, rounded to FP32.
A vocabulary of 64 has zero residual. Use `residual()` to pack preselected entries.
Reads and writes reject duplicate or invalid IDs, inconsistent normalizers,
nonfinite fields and any mismatch with the recomputed residual.

At T = 1, `probabilities()` distributes exactly `1 - r` over the 64 weights,
including when FP16 rounding makes their raw sum exceed one. The returned
doubles sum to 1.0 in record order with standard round-to-nearest arithmetic.
Quantization can change the original tail, especially for large logit offsets.
The loss is exact for the represented distribution. Omitted logits cannot be
recovered from their combined mass.

## Loss and gradients

Supply unscaled FP32 logits or log-softmax values. Dense rows use
`q = softmax(z / T)`. Teacher probabilities are raised to `1/T` and renormalized,
with residual mass split equally among omitted labels before scaling.
Temperatures must be in the positive normal FP32 range. The loss is in nats
without a T² factor. Batches sum losses and return row-major gradients.

- **Lumped** computes KL on the 64 retained labels and one aggregate tail.
  Top gradients are `(q_i - p_i) / T`. Each omitted gradient is
  `(Q_tail - P_tail) * q(i | tail) / T`. The tail has its own stable normalizer.
- **Uniform** computes full-vocabulary KL under the equal-mass tail model.
  All gradients are `(q_i - p_i) / T`.
- **distill_buckets** accepts 65 independent logits in record order, tail last.
  It scales both 65-way distributions directly and returns 65 gradients.
