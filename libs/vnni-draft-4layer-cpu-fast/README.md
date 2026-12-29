# vnni-draft-4layer-cpu-fast

A standalone MIT-licensed C++20 library for greedy speculative decoding on CPUs.
It runs four causal decoder layers with MXFP4 weights, blockwise Q8 activations
and FP32 accumulation. Applications supply the weights and verify the proposals
with their target model. No trained checkpoint is included.

## Build and test

Use CMake 3.20+ with GCC 13, Clang 18 or MSVC 19.44. The only link requirement
is platform thread support. The commands below use this workspace's build slot
wrapper. On systems without that wrapper, omit the `oss-build-slot` prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
oss-build-slot cmake -S . -B build-asan -DCMAKE_CXX_COMPILER=clang++-18 \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DDRAFT_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 \
  oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

For Visual Studio, add `-A x64` at configuration, `--config Release` at build
and `-C Release` at test. To embed, use `add_subdirectory` and link
`vnni_draft::vnni_draft`. Set `BUILD_TESTING` and `DRAFT_BUILD_BENCHMARK` to
`OFF` for the library alone.

## Generate proposals

```cpp
#include <vnni_draft/draft.hpp>

vnni_draft::Draft propose(const vnni_draft::Model& weights,
                          std::span<const std::uint32_t> prefix,
                          std::uint32_t last_token) {
    vnni_draft::Session session(weights, {.threads = 20, .tile_rows = 64});
    session.prefill(prefix);
    return session.draft(last_token, 4, 0.15f, {.top_k = 8});
}
```

Keep the session across calls for low latency. Each session owns its KV cache,
RoPE table, worker threads and scratch space. Use one caller per session.
Sessions can share an immutable model that outlives them. The thread count
includes the caller (1–256). Row tiles must be positive multiples of 32.
Valid `prefill`, `step`, `draft` and `rewind` calls allocate no heap storage.

- `step(input)` consumes one token. `draft(seed, K, threshold, selection)` consumes
  the seed and feeds each winner back until K proposals (2–6) or a confidence
  strictly below the threshold. The stopping proposal is included. Zero disables
  early stopping. Reserve context for all K inputs before starting.
- Read `steps[i].best[0].token` for `i < count`. The last proposed token is
  still unconsumed. After rejection, `rewind(position)` discards the cached
  suffix. Positions count consumed tokens. `rewind()` resets to zero.
- The head keeps 1–64 winners per worker, breaking ties by lower ID. It merges
  these lists without materializing the vocabulary logits. An optional strictly
  increasing `Selection::shortlist` skips all other rows. Confidence is the
  winner's stable softmax probability over every scored row, independent of
  `top_k`. A shortlist changes the probability denominator.
- Invalid arguments, out-of-range IDs and insufficient context throw standard
  exceptions before consuming input. Inference expects finite FP32 intermediates.

## Weight layout and execution

Construct `Model({hidden, intermediate, heads, head_dim, vocabulary, context})`.
Hidden sizes 2048–5120 include nonmultiples of 32. Smaller test models are
supported. All dimensions are positive, head dimension is even, and both
intermediate width and query width are at most 65536. Matrices are row-major,
one row per output. Fill each row with `pack(float_span, matrix.row(i))` or
write the blocks directly. Norm gains default to one and matrices to zero.

| Matrix | Rows | Columns |
|---|---:|---:|
| embedding, head | vocabulary | hidden |
| qkv, stacked queries then one shared key and value | (heads + 2) × head_dim | hidden |
| output | hidden | heads × head_dim |
| gate, up | intermediate | hidden |
| down | hidden | intermediate |

Each 17-byte block stores one E8M0 exponent (bias 127, 255 reserved) then
32 E2M1 nibbles, low first. Magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4 and 6.
Packing uses the block maximum's binary exponent minus two, clamps the scale
exponent at −127 and rounds to nearest with ties to even. Rows pad independently.
Q8 uses signed bytes rounded from the block maximum divided by 127, then a
least-squares fit of the shared scale to those codes. `quantize` and `dot`
also expose the reusable Q8 representation directly.

Each layer uses pre-normalized multi-query attention with adjacent-pair RoPE
(base 10000), then a pre-normalized SwiGLU feed-forward network. Residual addition
is fused with the RMS reduction (epsilon 1e-5). Normalization and paired gate/up
projections emit Q8 blocks directly for reuse across rows. The final residual
and RMSNorm feed the head. Runtime dispatch checks OS vector state, AVX2 and
FMA, then CPUID leaf 7 subleaf 1 EAX bit 4 for AVX-VNNI. ISA-specific files
are compiled separately. Other CPUs use the scalar kernel.

## Verification and latency

All 14 CTests passed with GCC 13.3 Release and Clang 18.1 ASan/UBSan on Linux.
The independent dense FP32 decoder matched Top-1 on 18/18 synthetic steps
with and without Q8 activation rounding. These include six small-model steps,
two each at H = 2048, 3073, 4096 and 5120, and all four steps of the H = 2048
benchmark. The scalar and SIMD paths also matched the retained logits exactly.
Quantization can change a near tie on other inputs. The allocation audit
counts global C++ allocation calls across 20 threads, starting at first use.

AVX2 ran natively. Intel SDE's Alder Lake profile exercised AVX-VNNI, including
all parity cases. QEMU exercised scalar dispatch. Windows targets cross-compiled
with MinGW. Native MSVC 19.44 and AVX-VNNI hardware were unavailable.

Native AVX2 timings on a Linux KVM guest reporting a Ryzen 7 5800X and **four
vCPUs**. The requested 20 threads oversubscribe this host. GCC 13.3 Release,
64-row tiles, synthetic dense weights, intermediate width H/2, four 64-wide
query heads, 8192 vocabulary entries, top 8, 64 cache slots. Each trial starts
with an empty cache and seed token 17. The timer covers four steps with early
stopping disabled. It excludes setup and rewind. Per-step time is the median
four-step time divided by four. Each row uses two warmups and 21 timed trials.

| Threads | H | Scored rows | ms/step | Median 4 steps (ms) | p95 4 steps (ms) |
|---:|---:|---:|---:|---:|---:|
| 20 | 2048 | 8192 | 2.131 | 8.525 | 9.012 |
| 20 | 4096 | 8192 | 4.219 | 16.874 | 19.775 |
| 20 | 5120 | 8192 | 4.741 | 18.966 | 22.925 |
| 4 | 2048 | 8192 | 1.252 | 5.009 | 5.303 |
| 4 | 4096 | 8192 | 2.610 | 10.441 | 10.938 |
| 4 | 5120 | 8192 | 3.675 | 14.699 | 15.173 |
| 20 | 2048 | 512 | 2.335 | 9.340 | 11.962 |

Full-head token checksums matched across thread counts. The 512-row shortlist
changed the proposals and showed no latency gain in this run.

```sh
./build-rel/draft_bench 20 21
./build-rel/draft_bench 4 21
./build-rel/draft_bench 20 21 2048 512
```
