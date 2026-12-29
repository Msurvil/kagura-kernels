# iq1s-static-lut-vnni

A standalone MIT-licensed C++20 static library for one gated MoE expert on x86-64.
It evaluates `down(SiLU(gate(x)) * up(x))` for 1–8 tokens. Each matrix stays
in standard 50-byte IQ1_S blocks. The library uses only the C++ standard
library and compiler intrinsics.

## Build and verify

Use CMake 3.20 or newer and an x86-64 compiler with AVX-VNNI intrinsics.
The following commands build the library, six tests and the benchmark.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_iq1s_vnni
```

For a separate ASan and UBSan build with Clang, run

```sh
cmake -S . -B build-sanitize -DCMAKE_CXX_COMPILER=clang++-18 \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DIQ1S_SANITIZE=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build-sanitize -j1 --output-on-failure
```

On Windows, use a recent x64 Visual Studio 2022 toolset that provides
`_mm256_dpbusd_avx_epi32`.

```powershell
cmake -S . -B build-msvc -G "Visual Studio 17 2022" -A x64
cmake --build build-msvc --config Release -j1
ctest --test-dir build-msvc -C Release -j1 --output-on-failure
.\build-msvc\Release\bench_iq1s_vnni.exe
```

The AVX2 and VNNI translation units use separate compiler flags. GCC and
Clang use `-mavx2` and add `-mavxvnni` only for `src/vnni.cpp`. MSVC uses
`/arch:AVX2` for both and the explicit VEX intrinsic for VNNI. Dispatch
checks AVX, OSXSAVE, XCR0, AVX2 and CPUID leaf 7 subleaf 1 bit 4 of EAX.
An unsupported kernel returns `Status::unsupported_kernel`. AVX-512 is
unnecessary. The SIMD tests and benchmark require at least AVX2.

## Use the library

Link the CMake target `iq1s` and include `<iq1s/iq1s.hpp>`. To build just
the library, configure with `-DBUILD_TESTING=OFF -DIQ1S_BENCHMARK=OFF`.

Each matrix is row-major with contiguous blocks. Gate and up have I rows
of H weights. Down has H rows of I weights. Both H and I must be positive
multiples of 256. The weight spans must outlive the view. Inputs and outputs
are contiguous token-major arrays of M × H floats. Provide disjoint buffers
and one scratch area per concurrent call. The scratch span can start at any
byte alignment.

```cpp
#include <iq1s/iq1s.hpp>
#include <vector>

struct Runner {
    iq1s::ExpertView expert;
    std::vector<std::byte> scratch;
    iq1s::Kernel kernel;

    // The caller owns the matrices and keeps them live for this runner.
    explicit Runner(iq1s::ExpertView view)
        : expert(view), scratch(iq1s::scratch_bytes(view, iq1s::max_tokens)),
          kernel(iq1s::supported(iq1s::Kernel::AVX_VNNI_StaticLutDeferred)
              ? iq1s::Kernel::AVX_VNNI_StaticLutDeferred
              : iq1s::Kernel::AVX2_StaticLutDeferred) {}

    iq1s::Status run(std::size_t m, std::span<const float> x, std::span<float> y) {
        return iq1s::forward(expert, m, x, y, scratch, kernel);
    }
};

// Given spans gate, up and down, construct once with
// Runner runner({{gate, i, h}, {up, i, h}, {down, h, i}});
```

`valid()` checks dimensions and exact span lengths. `scratch_bytes` returns
zero for invalid shapes. Scratch holds gate and up outputs and a Q8_K batch.
The same quantized input feeds both gate and up. After SiLU and multiplication,
the Q8_K space is reused for down. The forward call allocates no heap memory.

For one matrix, `gemv_q8` takes M × (columns / 256) caller-quantized blocks.
`gemv_fp32` and `forward_fp32` use scalar FP32 dequantization and the original
FP32 activations. The expert oracle takes the same scratch size as `forward`.

## Format and arithmetic

* `BlockIQ1S` holds a binary16 scale in `uint16_t d`, 32 low index bytes
  and eight 16-bit tags. Each tag describes 32 weights. Bits 0–11 supply
  four high index triples, bits 12–14 select an odd multiplier 1–15, and
  bit 15 selects −1/8 when set or +1/8 when clear.
* `iq1s_grid` in `<iq1s/grid.hpp>` is a constexpr array of 2,048 signed
  eight-weight entries. The stored two-bit digits expand to −1, 0 and +1.
  `pack_iq1s` accepts explicit indices and tags. The offline `quantize_iq1s`
  estimates ternary amplitudes, searches every codeword for both delta
  signs at each chosen odd scale, then refits the common scale.
* `BlockQ8K` holds a float scale, 256 signed bytes and 16 signed 16-bit
  sums of consecutive groups of 16. `quantize_q8_k` uses peak magnitude
  divided by 127, rounding to nearest with ties away from zero. Nonfinite
  inputs and scales that underflow produce a zero block.

Both decoders use an 8 KiB compile-time table of paired two-bit digits.
Each decoded vector is reused across all M tokens. For a subblock with
ternary weights `w`, signed activation bytes `a`, odd multiplier `s` and
delta sign `e` equal to +1 or −1, the integer contribution in eighths is

```text
s * (8 * dot(w + 1, a) + (e - 8) * (bsums[2*sb] + bsums[2*sb + 1]))
```

The unsigned bias allows AVX2 `vpmaddubsw` followed by `vpmaddwd`, or VEX
`vpdpbusd`. The scaled VNNI weight byte is at most 30. The AVX2 pair sum
has magnitude at most 512 before scaling. The block result fits int32.
Only the final block sum is scaled by `d_IQ1S * d_Q8K / 8` in FP32.

| Kernel suffix | Decode | Reduction per token and 256 weights |
| --- | --- | --- |
| `Baseline` | Variable shifts and masks | Eight immediate 256-bit sums |
| `StaticLutDeferred` | Aligned 32-byte `vpshufb` table | One eight-lane sum after all corrections |

For M ≥ 4 the deferred path combines four token reductions with
`vphaddd`, then adds the two 128-bit halves. Unused tail lanes are zero.
For smaller batches it reduces each vector individually. The two paths
apply identical floating-point scaling and accumulation order.

## Validation and cold-weight benchmark

CTest covers byte offsets, a fingerprint over the full grid, packing and
quantization, view and scratch validation, exact integer products over all
2,048 entries, and allocation counting via replacement `operator new`.
The full expert test compares every supported kernel bit for bit and
requires cosine ≥ 0.9995 **for every token** at H=5120, I=2304 and
M=1, 2, 4, 5, 8.

The single-threaded benchmark cycles through distinct synthetic experts
totaling at least 128 MiB. It flushes every weight cache line with
`CLFLUSH` and fences before each timed sweep. It alternates kernel order
and reports the median of three sweeps per kernel. Timing includes both
activation quantizations and the entire expert. GB/s counts compressed
weight bytes once per expert. Cosine is the lowest per-token value on
the first expert against the FP32 oracle, checked outside timing.

One GCC 13.3 Release run on an AMD Ryzen 7 5800X virtual CPU gave the
following AVX2 results. Timings vary with host load.

| H × I | M | Baseline ms | Deferred ms | Deferred GB/s | Cosine | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 × 1024 | 1 | 0.7539 | 0.5089 | 2.414 | 0.999791 | 1.481× |
| 2048 × 1024 | 4 | 1.5682 | 0.7870 | 1.561 | 0.999791 | 1.993× |
| 2048 × 1024 | 5 | 1.4594 | 0.7468 | 1.645 | 0.999791 | 1.954× |
| 2048 × 1024 | 8 | 2.0826 | 1.0151 | 1.210 | 0.999791 | 2.052× |
| 5120 × 2304 | 1 | 3.6026 | 2.4072 | 2.871 | 0.999838 | 1.497× |
| 5120 × 2304 | 4 | 6.9003 | 3.4051 | 2.030 | 0.999838 | 2.026× |
| 5120 × 2304 | 5 | 7.9337 | 3.9496 | 1.750 | 0.999809 | 2.009× |
| 5120 × 2304 | 8 | 11.4637 | 5.3788 | 1.285 | 0.999809 | 2.131× |

This host lacks AVX-VNNI. GCC 13 and Clang 18 emitted VEX `vpdpbusd`,
verified by disassembly. Native VNNI execution and Windows MSVC verification
remain outstanding.

## License and codebook provenance

[MIT](LICENSE). The IQ1_S numerical data was re-encoded from the MIT-licensed
[ggml table at revision 4ce0974](https://github.com/ggml-org/llama.cpp/blob/4ce0974e706b419540b3b3e94d08210963761654/ggml/src/ggml-common.h).
The FNV-1a fingerprint of the decoded bytes in index order is
`6703ed863501ae2e`. Building and running the library needs no external
source tree, model file, download or generator.
