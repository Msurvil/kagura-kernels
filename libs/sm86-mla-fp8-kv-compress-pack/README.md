# sm86-mla-fp8-kv-compress-pack

MIT-licensed C++20 reference codec and optional fused CUDA writer for MLA KV caches.
Each append takes **1–8 FP32 rows** of 512 latent and 64 RoPE values. A 2,304-byte
row becomes one **576-byte slot** including scales, a 4× size reduction. Both paths
use caller-owned buffers and require no third-party libraries.

## Build and test

Use CMake 3.25+ and a C++20 compiler. CUDA defaults on when CMake finds a CUDA
compiler. Use a C++20-capable toolkit (NVCC 12+) or pass `-DENABLE_CUDA=OFF`.
The `oss-build-slot` prefix below is the shared host's build scheduler. Omit it
on machines without that scheduler.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/mla_bench
```

For Visual Studio use `--config Release` when building and `-C Release` with CTest.
For a Linux sanitizer run, configure a separate Debug build with `-DENABLE_CUDA=OFF`
and `-DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all"`.

## Use

Link `mla_pack` for CPU calls. Rows are appended oldest first.

```cpp
#include <mla/pack.hpp>

int main() {
    mla::Row rows[2]{};
    rows[1].c_kv[0] = 1.0f;
    mla::Slot ring[3]{};
    std::uint32_t next = 2;
    if (!mla::pack(rows, ring, next)) return 1; // writes slots 2 and 0
    mla::Row restored{};
    mla::unpack(ring[0], restored);
    return next == 1 ? 0 : 1;
}
```

The initial cursor is reduced modulo capacity. The final cursor is
`(initial + M) mod capacity`, even if M exceeds capacity. Only the newest
`min(M, capacity)` rows survive. Invalid sizes leave storage untouched.
Capacity must be in `[1, UINT32_MAX]`. Use disjoint buffers.

For CUDA, link `mla_cuda`, include `<mla/cuda.hpp>` and check the returned
`cudaError_t` from `mla::pack_async(d_rows, M, d_ring, capacity, d_next, stream)`.
Initialize the device cursor before use. One thread block uses four warps per
surviving row to compute scales, encode both vectors and advance the cursor.
The call enqueues one kernel without allocation or synchronization. Capture on
a non-default stream and keep device addresses valid across replays. Each replay
reads the current rows and cursor. Serialize writers and readers of the same
ring with stream order or events. Check asynchronous errors at completion.

## Slot format

Rows and slots have 16-byte alignment. Scales use native IEEE binary32.

| Offset | Bytes | Contents |
|---:|---:|---|
| 0 | 512 | `c_kv`, FP8 E4M3fn |
| 512 | 32 | `k_pe`, FP4 E2M1, even channel in the low nibble |
| 544 | 16 | Four latent scales, one per 128 channels |
| 560 | 16 | Four RoPE scales, one per 16 channels |

NaNs and infinities become +0. Each block uses its maximum absolute value
divided by 448 or 6, with scale 1 for all-zero blocks and a floor of the
smallest positive binary32 value. The writer divides by the stored scale,
rounds to nearest with ties to even, preserves signed zero and saturates to
finite codes. Unpack multiplies by the scale and clamps overflow. Reserved FP8
codes 0x7f and 0xff decode as NaN. Use default IEEE rounding with gradual
underflow and without fast math.

## Verification and measurements

Tests cover every FP8 byte, every FP4 pair, midpoint neighbors, extreme scales,
independent nearest-code comparisons, ring wrap and allocation counts. On 64
seeded rows the relative L2 errors were **2.51% latent** and **10.35% RoPE**
after normalizing each block by its input peak.

CPU measurements on a Linux VM reporting an AMD Ryzen 7 5800X, Clang 18.1.3
Release, one pinned thread. Each value is the median of seven samples of
4,096 appends after warmup, reusing inputs and a 256-slot ring. Effective
GB/s counts 2,880 logical bytes per row. Output GB/s counts 576. The cursor
is excluded and these figures describe hot buffers.

| M | ns/append | Effective GB/s | Output GB/s |
|---:|---:|---:|---:|
| 1 | 497.71 | 5.786 | 1.157 |
| 2 | 985.75 | 5.843 | 1.169 |
| 3 | 1477.42 | 5.848 | 1.170 |
| 4 | 1968.12 | 5.853 | 1.171 |
| 5 | 2460.09 | 5.853 | 1.171 |
| 6 | 2958.00 | 5.842 | 1.168 |
| 7 | 3449.61 | 5.844 | 1.169 |
| 8 | 3919.94 | 5.878 | 1.176 |

NVCC 12.8.93 produced an `sm_86` kernel with 35 registers per thread, zero
stack, zero spills and **zero local bytes** per `cuobjdump`. No GPU was
available for runtime verification or timings. CUDA CTests check the binary
when `cuobjdump` is available. With a compatible device they also check
`cudaFuncGetAttributes`, byte parity and graph replay, and run `mla_cuda_bench`.
The GPU benchmark uses CUDA events around 32 graph replays of 128 appends
each, excluding setup and transfers. Device tests return skip code 77 when
no compatible device or driver is available.
