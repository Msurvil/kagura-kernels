# vnni-q80-avx2-lmhead-offload

MIT-licensed, dependency-free C++20 vocabulary projection for x86-64 CPUs.
For each of 1–8 hidden states of width 5120, the library returns 64 ordered
token IDs and FP32 logits, plus a double-precision log-sum-exp over **all**
tokens. The target vocabulary range is 32,768–131,072. Smaller vocabularies
down to 64 also work.

## Build and use

Use CMake 3.21+ and a compiler with AVX-VNNI intrinsics (GCC 13, Clang 18
or MSVC 19.44, for example). The project uses only the C++ standard library
and system threads. On this development host, `oss-build-slot` limits concurrent
builds. Omit that prefix on machines without the wrapper.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel --config Release -j1
oss-build-slot ctest --test-dir build-rel -C Release --output-on-failure -j1
./build-rel/lmhead_bench 4 32768 1 9
```

Use `add_subdirectory` and link `lmhead::lmhead`. Construct the projector once
and reuse it. For example, a one-state decode step can use this function.

```cpp
#include <lmhead/lmhead.hpp>

lmhead::Status decode(std::span<const lmhead::Q8_0> weights,
                      std::span<const float> hidden, lmhead::Result& result) {
    static lmhead::Projector cpu(4);
    return cpu.project(weights, hidden, {&result, 1});
}
```

Weights are contiguous row-major `[V,5120]`, states are `[M,5120]`, and the
output span has M elements. The weight span determines V. Each Q8_0 row
contains 160 blocks of 34 bytes, each a native-endian IEEE binary16 scale
followed by 32 signed bytes. A value equals the scale times the signed code.
BF16 weights store the high 16 bits of an FP32 number.

| Weight type | State type | Fastest supported instruction path |
|---|---|---|
| `Q8_0` | `float` | AVX2 sign extension, dequantization and FMA |
| `BF16` | `float` | AVX2 widening, shift and FMA |
| `Q8_0` | `Q8_0` | AVX-VNNI VPDPBUSD with bias correction, or AVX2 split-byte products |

Float states retain their input precision. The packed overload accepts already
quantized states. Runtime selection checks OS YMM support, AVX2, FMA and
CPUID leaf 7, subleaf 1, EAX bit 4 for AVX-VNNI. A scalar implementation
covers older CPUs. Pass an optional `Backend` to force a supported path.
Invalid backends or thread counts outside 1–256 throw `std::invalid_argument`.

The caller participates in the thread count. Each persistent worker scans
one contiguous vocabulary slice, sharing each weight row across the batch.
For each state it maintains a 64-entry heap and a running maximum and
rescaled sum of exponentials. Merging the heaps breaks ties by lower token
ID. Only the final 64 entries are sorted. Scratch space is independent of V
and `project` allocates nothing. Calls on one projector serialize.
`Status::invalid_shape` and `Status::non_finite` leave the output unchanged.

## Numerical checks

With float states, eight FP32 lanes accumulate FMAs by column modulo eight.
For two Q8_0 operands, each lane first sums four exact signed code products
per block, then accumulates an FMA with the product of the two scales.
Both paths fold lanes at strides 4, 2 and 1. Use the default rounding mode
and avoid fast math.

Tests sort a dense FP32 reference and require exact token IDs and logit bits
for that order. At V = 32,771 they also compare all 64 ordered IDs against
a separate left-to-right FP32 projection of dequantized values. Other summation
orders can change rankings for nearly tied inputs. The log-sum-exp check uses
a two-pass long-double reference. Floating-point rounding can vary slightly
with the thread count.

## Measured performance

GCC 13.3 Release, Linux KVM guest with four Ryzen 7 5800X vCPUs, native AVX2
and FMA. Each cell reports **median ms / effective GB/s**. The benchmark
takes `threads V M repetitions`, warms up twice, then times nine complete
calls here, including worker synchronization, selection and normalization.
GB/s counts the weight matrix once per call (decimal GB), even for M = 8.
Host contention can affect these timings.

| Threads | V | M | Q8_0 / FP32 | BF16 / FP32 | Q8_0 / Q8_0 |
|---:|---:|---:|---:|---:|---:|
| 1 | 32,768 | 1 | 22.795 / 7.820 | 23.768 / 14.117 | 11.222 / 15.885 |
| 4 | 32,768 | 1 | 13.355 / 13.347 | 18.194 / 18.443 | 9.968 / 17.883 |
| 4 | 32,768 | 8 | 32.470 / 5.490 | 24.429 / 13.736 | 24.585 / 7.251 |
| 4 | 131,072 | 1 | 42.070 / 16.949 | 55.741 / 24.079 | 23.752 / 30.020 |
| 4 | 131,072 | 8 | 70.476 / 10.117 | 57.911 / 23.176 | 57.931 / 12.308 |

All 13 CTests passed in GCC Release and Clang 18 ASan/UBSan builds, including
the multi-thread allocation audit. Intel SDE Alder Lake emulation exercised
AVX-VNNI dispatch and packed parity. The host lacks native AVX-VNNI.
The Windows build was cross-compiled with MinGW. MSVC was unavailable.
