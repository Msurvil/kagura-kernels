# top64-logit-kld-bench

A standalone MIT-licensed C++20 library for saving and comparing next-token logit rows.
Each archive stores a 32-byte header and 536 bytes per token. At a vocabulary of
131,072, sixteen rows occupy 8,608 bytes instead of 8 MiB of dense FP32 logits.

Extraction and comparison use fixed stack storage and allocate no heap memory on
valid input. The library needs only the C++ standard library and compiler intrinsics.
Archive storage and text formatting allocate.

## Build and test

Use CMake 3.20 or newer. On Linux, use GCC or select Clang with
`-DCMAKE_CXX_COMPILER=clang++` when configuring a fresh build directory.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build -j1 --output-on-failure
./build/bench_top64_kld
```

On Windows with Visual Studio 2022 and the C++ workload, run these commands in PowerShell.

```powershell
cmake -S . -B build -A x64
cmake --build build --config Release -j1
ctest --test-dir build -C Release -j1 --output-on-failure
./build/Release/bench_top64_kld.exe
```

For a separate Linux ASan and UBSan run, use the following build.

```sh
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DTOP64_SANITIZE=ON
cmake --build build-san -j1
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-san -j1 --output-on-failure
```

The benchmark uses sixteen deterministic, correlated pairs of rows at V = 131,072.
It reports the median of five warmed batches per backend. The compression ratio
includes the archive header. Timings exclude input generation and serialization.

## Use the library

Use `add_subdirectory(top64-logit-kld-bench)` and link `top64::top64` in CMake.
Set `TOP64_BUILD_BENCHMARK=OFF` to omit the benchmark. The public API is in
[`include/top64/top64.hpp`](include/top64/top64.hpp).

```cpp
#include <top64/top64.hpp>
#include <algorithm>
#include <array>
#include <iostream>

int main() {
    std::array<float, 128> reference{}, candidate{};
    candidate[0] = 0.25f;
    constexpr std::uint32_t target = 97;
    auto p = top64::extract_topk_record(reference, target);
    auto q = top64::extract_topk_record(candidate, target);
    top64::TopKLogitArchive archive{128, 42, {p}};
    auto bytes = archive.serialize();
    auto loaded = top64::TopKLogitArchive::deserialize(bytes);

    float floor = *std::min_element(candidate.begin(), candidate.end());
    auto result = top64::compare_sparse_records(loaded.records[0], q, 128, floor);
    top64::SuiteAggregator suite;
    suite.add(result);
    auto report = suite.summary({.max_mean_kld = 0.01, .max_top1_disagreement = 0.05});
    std::cout << report.markdown() << report.json() << '\n';
    return report.passed ? 0 : 1;
}
```

Pass finite logits, a target in range and a vocabulary of 64 to 2³²−1 entries.
Compare extracted or deserialized records for the same vocabulary, tokenizer, position
and target. Malformed input raises `std::invalid_argument`. The optional
`min_cand_logit` must be a guaranteed lower bound on **every** candidate logit.
The lowest retained logit is generally too high. Keep the floor separately if
comparing archived data later.

### Runtime dispatch

`Backend::Auto` checks CPUID for AVX, OSXSAVE, FMA and AVX2 and checks XCR0 for
XMM and YMM state. Only `src/avx2.cpp` gets `/arch:AVX2` on MSVC or
`-mavx2 -mfma` on GCC and Clang. The baseline path also supports non-x86 builds.
`Backend::Scalar` always selects scalar code. An explicit `Backend::AVX2` request
throws `std::runtime_error` when `avx2_available()` is false. CI checks for AVX2
before running parity tests on Linux and Windows.

Extraction scans for the maximum while filtering candidates against the worst
entry of a fixed 64-element heap. Equal values favor smaller IDs. The second pass
sums only omitted weights, retaining small tails without subtraction. Both kernels
use the same range-reduced degree-13 exponential and FP64 summation order, with
compensation across 512-element blocks. Use default IEEE round-to-nearest settings
with gradual underflow and leave fast-math disabled.

## Reading the scores

P is the reference and Q the candidate. All logarithms are natural. Comparison uses a
128-slot stack hash table for expected O(K) ID matching. The retained probabilities
use the full softmax normalization, reconstructed from the top weights and tail mass
to preserve precision with large common logit offsets.

- `kl_shared` and `js_shared` are the exact contributions on the intersection of
  the top sets, up to FP64 rounding. The partial KL sum can be negative.
- `kl` and `js` estimate the full divergences by spreading each omitted mass
  uniformly over its V−64 IDs. The bounds apply to the original full distributions.
- `top1_match` compares winning IDs. `top5_overlap` is the intersection size divided
  by five. `top1_prob_delta` is the change in maximum probability.
- `cosine_similarity` aligns raw logits by ID and fills absent coordinates with
  zero. Two zero vectors score one and a single zero vector scores zero.
- `target_nll_delta` is candidate NLL minus reference NLL, including for targets
  outside the top sets. Suite perplexity is exp(mean target NLL) for each model.
  `delta_ppl` is candidate perplexity minus reference perplexity.

The streaming gate passes a nonempty suite when both mean estimated KL and the
fraction of top-1 disagreements are at or below their respective thresholds.
Markdown and JSON include the decision and mean bounds. Nonfinite numbers such
as an unbounded KL ceiling or overflowing perplexity appear as JSON `null`.

### Why the bounds hold

Write S for the shared IDs, A for P-only retained IDs and B for Q-only retained
IDs. Let a = P(A), b = Q(B), t = P's tail mass and u = Q's tail mass.
The shared terms are included in every bound.

For the lower bounds, group all remaining IDs into A and its complement outside S.
The two mass vectors are (a, t) and (x, b+u−x), where 0 ≤ x = Q(A) ≤ u.
The log-sum inequality makes each grouped divergence a lower bound. Both grouped
objectives are convex in x and minimized at proportional masses, subject to the
cap u. When ab > tu, add the two contributions for (a, u) and (t, b).
Otherwise add the single grouped contribution for (a+t, b+u).

For the KL ceiling let L be the supplied logit floor minus the candidate log
normalizer. Every log qᵢ is at least L and each omitted pᵢ is at most
min(t, p₆₄). Thus the extra KL above the shared sum is at most

```text
sum over i in A of pᵢ (log pᵢ − L)  +  t (log min(t, p₆₄) − L).
```

Zero mass contributes zero. Without a floor the library returns +∞ for the KL
upper bound whenever V > 64. The JS contribution outside S is at most
½ log(2) (a+t+b+u), since the midpoint distribution dominates half of either
distribution. Total JS never exceeds log(2).

The inequalities are mathematical bounds with outward numerical margins for FP64
rounding and loss of precision in 1−tail. Below the normal FP64 range the grouped
KL lower bound uses a conservative denominator. A tail that rounds to zero has
lost its log mass, so the point estimate uses the smallest normal FP64 probability
for missing log values. The test suite checks the brackets directly against an
independent dense FP64 oracle, including peaked, flat and shifted 32,768-way rows.

## Archive version 1

All numbers are little-endian, with IEEE binary32 and binary64 floats and no
padding. The header has the following layout.

| Offset | Field | Encoding |
|---:|---|---|
| 0 | magic | ASCII `T64L` |
| 4 | version | u16, 1 |
| 6 | k | u16, 64 |
| 8 | vocab_size | u32 |
| 12 | num_tokens | u64 |
| 20 | model_tag_hash | u64, caller supplied |
| 28 | crc32 | u32 |

CRC-32/ISO-HDLC uses the reflected polynomial `0xedb88320`, initial and final
XOR `0xffffffff`, and a 256-entry table. It covers header bytes 0–27 followed by
all records, skipping the checksum field. It detects accidental corruption.

| Record offset | Field | Encoding |
|---:|---|---|
| 0 | target_token_id | u32 |
| 4 | target_logit | f32 |
| 8 | log_sum_exp | f64 |
| 16 | tail_prob | f64 |
| 24 | ids | 64 × u32 |
| 280 | logits | 64 × f32 |

The decoder checks the exact length, including overflow, and CRC before allocating
records. It rejects nonfinite values, invalid IDs, duplicates, inconsistent targets
or mass statistics, and ordering violations. Entries are sorted by decreasing
logit and then increasing ID. Empty archives are valid.

## License

[MIT](LICENSE)
