# vnni-mxfp4-2row-m5-fused

A standalone C++20 library for one MoE expert. It computes
`Down(SiLU(Gate(x)) * Up(x))` for 1–8 tokens. The API uses caller-owned
storage and has no runtime dependencies beyond the C++ standard library.
[MIT license](LICENSE).

## Build and test

Use CMake 3.21+ and a C++20 compiler with AVX-VNNI intrinsics on x86
(GCC 13, Clang 18 or MSVC 19.44, for example). The commands below use
the shared host's `oss-build-slot` wrapper. Omit that prefix on a local machine.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel --config Release -j1
oss-build-slot ctest --test-dir build-rel -C Release -j1 --output-on-failure
./build-rel/bench/mxfp4_bench
```

For ASan and UBSan on GCC/Clang, configure a separate directory with
`-DMXFP4_SANITIZE=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo`. For integration,
use `add_subdirectory` and link `mxfp4::mxfp4`. Tests and the benchmark
are off by default as a subproject.

## Calling the expert

```cpp
#include <mxfp4/mxfp4.hpp>
#include <vector>

mxfp4::Status evaluate(mxfp4::Expert weights, std::span<const float> x,
                       std::span<float> y) {
    using namespace mxfp4;
    constexpr Shape s{5120, 2304, 5};
    std::vector<Q8> input(s.tokens * blocks(s.hidden));
    std::vector<Q8> work(s.tokens * blocks(s.intermediate));
    auto status = quantize(s.hidden, s.tokens, x, input);
    if (status != Status::ok) return status;
    return fused_q8(s, weights, input, work, y);
}
```

Allocate buffers once outside a hot loop. Reuse `input` for experts sharing
the same tokens. Concurrent calls can share read-only inputs and weights.
Give each call separate scratch and output. `fused` accepts float input and
needs both Q8 buffer sizes combined as scratch. `project` applies one matrix.

- Input and output are token-major, each with `M * H` floats. Positive H and I
  may have partial blocks or odd row counts. Gate and up each have
  `I * blocks(H)` row-major blocks. Down has `H * blocks(I)`.
- A `Block` is 17 bytes. Byte 0 is E8M0 (`2^(e-127)`, including e=0, with
  255 reserved for NaN). Bytes 1–16 hold signed E2M1, low nibble first.
  Each row ends on a block boundary. Padding weights are ignored.
- `quantize` uses a symmetric scale of peak magnitude divided by 127 per
  32 values. An all-zero block has zero scale. A nonfinite input sets the
  block scale to NaN. Q8 blocks are indexed by `block * M + token`, with
  even elements followed by odd elements and zero-filled tail positions.
- The default is `Options{Backend::automatic, Rows::two}`. Forcing a missing
  backend returns `Status::unsupported_backend`. Invalid dimensions and
  short buffers return errors before any writes.

## Kernel design

Each SIMD path unpacks both nibbles inside YMM registers using a
`vpshufb` table of twice the E2M1 values. Both rows reuse the same Q8
magnitude and transfer its sign to the weights. AVX2 uses `vpmaddubsw`
and `vpmaddwd`. AVX-VNNI uses VEX `vpdpbusd`. The dedicated 2×5 loop packs
both rows into five YMM accumulators. A single-row kernel handles odd tails.
Gate and up reductions feed SwiGLU immediately. A 32-row tile is quantized
for down without storing full gate or up matrices.

Dispatch checks OS support for XMM/YMM state, AVX2 and FMA before testing
CPUID leaf 7, subleaf 1, EAX bit 4 for AVX-VNNI. ISA flags apply only to
the two SIMD translation units. Other architectures use scalar code.
`-DMXFP4_SIMD=OFF` selects a scalar-only build.

## Verification

The 13 CTests cover layout, extremes, tails, validation, dispatch, backend
parity, fused results and a global C++ allocation audit. The accuracy tests
compare each output token with an independent double-precision evaluation
of the packed weights and original float input, without Q8 rounding.
For deterministic test data across M=1–8 and both row layouts, the minimum
cosine was **0.999946036** at H=5120, I=2304 and **0.999941261** at
H=257, I=99. The test threshold is 0.9995. Results depend on the
input distribution and weights.

## Cold-weight benchmark

Measured on Linux with GCC 13.3 Release, native AVX2/FMA, H=5120 and
I=2304. The KVM guest reported a Ryzen 7 5800X and exposed **four logical
CPUs**, so the 20 workers were oversubscribed. The guest lacked AVX-VNNI.
Intel SDE 10.17 (Alder Lake) ran the VNNI correctness tests separately.

| M | 1-row ms | 2-row ms | 1-row GB/s | 2-row GB/s | 2-row speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 15.716 | 18.860 | 23.925 | 19.937 | 0.833× |
| 5 | 43.354 | 39.905 | 8.673 | 9.423 | 1.086× |

Each worker runs `fused_q8` on a distinct expert. After warm-up, the benchmark
alternates row order and reports the median of seven sweeps per layout.
It flushes all 358.594 MiB of weights with CLFLUSH and MFENCE before each
timed sweep. Timing includes SwiGLU and intermediate quantization, excluding
input quantization, thread creation and flushing. GB/s is effective packed
weight throughput, computed as 376,012,800 bytes divided by elapsed seconds
and 10⁹. Each matrix counts once regardless of M. Both layouts must agree
to cosine ≥ 0.9995 per token. Run `mxfp4_bench [auto|scalar|avx2|vnni]` on a
CLFLUSH-capable host to measure a specific backend.
