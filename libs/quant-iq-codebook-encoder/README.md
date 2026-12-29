# quant-iq-codebook-encoder

A standalone MIT C++20 library for quantizing 256 floating-point weights into
48 or 64 bytes, including all scales and signs. Encoding, decoding and evaluation
use fixed storage and require no heap allocations or external libraries.

## Build and run

Use CMake 3.20 or newer and a C++20 compiler. The local `oss-build-slot`
prefix schedules builds here. Omit it on machines without the scheduler.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
build-rel/iq_codebook_bench
build-rel/iq_codebook_bench --scalar

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DIQ_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For multi-configuration generators, add `--config Release` when building
and `-C Release` when testing. The sanitizer option requires GCC or Clang
with ASan and UBSan. Use `-DIQ_ENABLE_AVX2=OFF` for a scalar-only build.
To embed the library, use `add_subdirectory` and link `iq::iq`.

## One block

```cpp
#include <iq/codec.hpp>
#include <iq/metrics.hpp>

std::optional<iq::metrics> round_trip(std::span<const float> x,
                                      std::span<const float> importance = {}) {
    iq::block15 packed;  // Use iq::block20 for 2.0 bpw.
    std::array<float, iq::block_size> y;
    if (!iq::encode(x, packed, importance, {.iterations = 2}) ||
        !iq::decode(packed, y)) {
        return std::nullopt;
    }
    return iq::evaluate(x, y, importance);
}
```

Encoding requires 256 finite values, a positive iteration count and either
empty importance (uniform) or 256 finite nonnegative weights. Zero total
importance produces an all-zero block. Decoding requires 256 output slots.
Both operations leave the destination unchanged on failure. Automatic search
uses AVX2 when available. An explicit `iq::backend::avx2` request fails if
`iq::avx2_available()` is false.

`evaluate` accepts equal nonempty spans of any length and returns an empty
optional for invalid inputs. MSE divides weighted squared error by total
importance. SQNR is 10 log₁₀ of signal energy over error energy. Zero error
gives +∞, zero signal with nonzero error gives −∞. Cosine is one for two
zero-energy signals and zero for only one. All-zero weights give zero MSE.

## Wire format

Each block has 32 eight-lane vectors. Two consecutive vectors share an
unsigned scale multiplier `q`. Offsets below are inclusive byte ranges.
Fields within each stream start at the least significant bit, in vector or
subblock order. The block step `d` is little-endian IEEE binary32.

| Format | Bytes | bpw | d | 32 indices | 32 signs | 16 multipliers |
|---|---:|---:|---|---|---|---|
| Ternary | 48 | 1.5 | 0–3 | 4–35 | 36–39, 1 bit | 40–47, 4 bits |
| Quaternary | 64 | 2.0 | 0–3 | 4–35 | 36–51, 4 bits | 52–63, 6 bits |

The decoder computes `float(double(d) * q * lane)` with a single final rounding.
It rejects negative or nonfinite steps and steps above the largest finite float
divided by 15 (ternary) or 189 (quaternary). Every index and sign combination
is valid. `iq::codeword` returns the signed integer lanes.

* **Ternary** uses 48 nonzero support masks. Rotate each hexadecimal seed left
  by successive bit counts starting at zero, in the order
  `01×8, 03×8, 11×4, 0b×8, 25×8, 33×4, f4×8`. Bit zero denotes lane zero.
  A support of size `k` contributes `2^(k-1)` consecutive indices. The first
  occupied lane is +1. Low-to-high bits of the local index negate the remaining
  occupied lanes in order. The sign bit negates the full vector.
* **Quaternary** uses the low index nibble to select a mask of magnitudes
  raised from 1 to 3. The masks are zero, the eight single bits in order,
  the four even rotations of `0b`, then `55, 0f, f0` in hexadecimal.
  High index bits 4–7 negate their corresponding lanes. Sign bit `k` flips
  lanes `k` and `k+4`.

## Fitting and verification

Each subblock starts from its weighted RMS times 1.22 or 0.52, respectively.
The largest initial scale sets the common step. Each pass selects nearest
vectors, rounds and clamps the least-squares multiplier for each subblock,
then refits the common step by weighted least squares. The encoder retains
the best rounded reconstruction seen. An already converged block can tie.

At fixed scale `s = d * q`, all occupied signs can match the input. Raising
a magnitude from `l` to `h` changes squared error by a common positive factor
times `w * ((h+l)*s - 2*abs(x))` for positive `s`. This reduces 512 or 4,096
signed candidates to 48 or 16 mask sums. AVX2 scores four masks at once
from pairwise sums. Both paths break ties by the earliest mask.

Nine tests cover exhaustive search comparisons, codebook uniqueness, wire
images, backend parity, scale fitting, weighting, boundary values, allocation
counts and metrics. On 128 seeded test blocks, two passes lowered mean MSE
from 0.041673 to 0.041511 at 1.5 bpw and 0.030007 to 0.029570 at 2.0 bpw.
With two lanes per vector weighted 100×, fitting with importance reduced
weighted MSE by **56.57%** and **49.65%**, respectively, versus uniform fitting.

## Measured slab benchmark

A fixed seed generates 2,048 × 2,048 approximately Gaussian weights with
row-dependent scales, 0.5% fourfold outliers and 32× importance on roughly
one in eight columns. Times are single-thread medians of five two-pass encodes
after one warm-up, excluding generation, decoding and evaluation. The measured
host ran Linux x86-64 on a Ryzen 7 5800X with GCC 13.3 in Release mode.

| Fitting | bpw | AVX2 Mweights/s | Scalar Mweights/s | AVX2 ns/block | SQNR dB | Cosine | Weighted SQNR dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 1.5 | 53.94 | 30.50 | 4745.6 | 5.615 | 0.851767 | 5.616 |
| Uniform | 2.0 | 65.32 | 61.68 | 3919.4 | 7.158 | 0.898663 | 7.149 |
| Weighted | 1.5 | 49.35 | 35.63 | 5187.0 | 4.715 | 0.813829 | 8.743 |
| Weighted | 2.0 | 59.86 | 58.60 | 4276.5 | 5.957 | 0.864760 | 10.044 |

Both backends produced the same reported quality. On this slab, weighting
improved SQNR for the weighted objective at the cost of lower unweighted SQNR
and cosine.
