# mxfp4-e2m1-avx-vnni-gemv

MIT-licensed, single-threaded C++20 kernels for x86-64. Compute one to eight
token projections or one complete SwiGLU expert on packed OCP MXFP4 weights.
The static library needs only the C++ standard library.

## Build and check

Use CMake 3.20+ and a compiler with AVX-VNNI intrinsics, such as GCC 13,
Clang 18 or a current Visual Studio 2022 x64 toolset. ISA options apply only
to the SIMD source files. The MSVC configure step checks the emitted VEX
instruction. Keep global compiler flags at the baseline ISA for runtime dispatch.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j1
ctest --test-dir build -C Release -j1 --output-on-failure
./build/bench_mxfp4_moe -j1
```

With the Visual Studio generator, add `-A x64` to configuration and run
`build/Release/bench_mxfp4_moe.exe -j1`. For Linux ASan and UBSan checks, use

```sh
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMXFP4_SANITIZE=ON
cmake --build build-san -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-san -j1 --output-on-failure
```

## Layout and calls

Link `mxfp4::mxfp4` via `add_subdirectory` and include `<mxfp4/mxfp4.hpp>`.
A 17-byte `BlockMXFP4` starts with E8M0, followed by 16 packed bytes.
Byte `qs[j]` holds element `j` in bits 0–3 and element `j+16` in bits 4–7.
Each nibble has a sign bit and a magnitude from 0, 0.5, 1, 1.5, 2, 3, 4, 6.
The block scale is `2^(e8m0-127)`, including `2^-127` for zero. Byte 255
denotes NaN. Leave gradual underflow enabled for subnormal scales.

A matrix stores one output feature per row. Column counts must be positive
multiples of 32. Matrix strides count blocks, token strides count floats.
All views borrow their storage. For example, given packed block spans
`gate`, `up`, `down` and contiguous float spans `x`, `y`, `g`, use

```cpp
using namespace mxfp4;
Mxfp4ExpertView e{H, I, {gate, I, H, H / 32}, {up, I, H, H / 32},
                         {down, H, I, I / 32}};
std::vector<std::byte> work(scratch_bytes(H, I, 8)); // allocate once

auto s1 = gemv(e.gate, M, {x, H}, {g, I}, work); // g[M,I] = x * gate^T
auto s2 = forward(e, M, {x, H}, {y, H}, work);   // y[M,H]
```

Check for `Status::ok` on each call. Use `gemv_scratch_bytes(K, max_M)`
for GEMV alone. Sizing helpers return zero on invalid sizes. Keep outputs
and scratch disjoint from one another and from inputs and weights. Each
concurrent call needs its own scratch. Neither kernel allocates.

## Execution and measurement

`Backend::Auto` checks CPU and OS vector support, preferring AVX-VNNI,
then AVX2+FMA, then scalar FP32. An explicit unsupported request returns
`Status::unsupported_backend`. SIMD kernels pair gate and up rows and apply
SiLU in groups of eight. Only the gated intermediate and optional Q8 data
occupy caller scratch. The down projection reuses the Q8 space.

AVX2 uses FP32 activations. AVX-VNNI quantizes finite activations per 32
values to signed bytes in [−127, 127] with an FP32 scale. Doubling E2M1
weights gives exact integers. VEX `VPDPBUSD` multiplies their magnitudes
by sign-adjusted activations, then FP32 FMA applies both scales and ½.
Activation quantization is lossy. Tests check per-token cosine against
scalar FP32 at 0.9998 for AVX2 and 0.9995 for VNNI. Native VNNI tests
require CPUID leaf 7, subleaf 1, EAX bit 4.

The benchmark cycles through over 128 MiB of other weights between visits
to each expert. It reports the median of three complete timed sweeps after
warm-up, minimum token cosine and speedup over scalar. Effective GB/s counts
the three packed matrices once per expert. Actual DRAM traffic depends on
cache size and reuse. Unavailable backends are identified in the output.
