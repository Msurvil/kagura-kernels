# ddr5-nt-store-promo-memcpy

A dependency-free C++20 library for copying 7–10 MiB expert weights into caller-owned RAM.
Use streaming stores when the destination is cold and other work needs the cache.
For immediate reuse, measure the regular and platform copies too. [MIT license](LICENSE).

## Use

Add this directory with CMake's `add_subdirectory` and link `ddr5::promo_memcpy`.

```cpp
#include <ddr5/promo_memcpy.hpp>

void promote(void* ram, const void* weights, std::size_t bytes) {
    ddr5::copy_nt(ram, weights, bytes);
}
```

All three functions return `dst`, allocate nothing and accept any alignment. Use valid,
disjoint byte ranges. Identical pointers are a no-op and zero bytes permits null pointers.

| Function | Store policy |
| --- | --- |
| `ddr5::copy_nt` | Stream whole 64-byte destination lines with two `_mm256_stream_si256` stores each. Copy partial edges with `std::memcpy` and issue one `_mm_sfence` if streaming occurred. |
| `ddr5::copy_regular` | Use `_mm256_storeu_si256` for full vectors and `std::memcpy` for the remainder. |
| `ddr5::copy_memcpy` | Use the platform's `std::memcpy`, which may itself stream. |

A 64-byte aligned destination skips the prefix. Source loads can be unaligned.
`ddr5::avx2_available()` reports whether the build, CPU and OS support the SIMD path.
Otherwise all functions use `std::memcpy`. Only the kernel translation unit gets SIMD
flags. Byte copies use no FMA or VNNI instructions. Use normal release/acquire
synchronization when publishing the result to another thread.

## Build and verify

Use CMake 3.21+ and a C++20 compiler. The `oss-build-slot` prefix schedules builds
on the shared host. Omit it elsewhere.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel --config Release -j1
oss-build-slot ctest --test-dir build-rel -C Release -j1 --output-on-failure
./build-rel/promo_bench 256
```

With Visual Studio, run `build-rel/Release/promo_bench.exe`. Configure with
`-DDDR5_ENABLE_AVX2=OFF` to exercise the portable fallback. For ASan and UBSan
on Linux, use a separate build with `-DCMAKE_BUILD_TYPE=RelWithDebInfo` and
`-DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"`.
The 11 CTests include all 4,096 offset pairs for sizes 0–575, guarded pages,
random and expert-sized payloads, reader publication and a C++ allocation audit.

## Measurements

Ubuntu 24.04, GCC 13.3 Release, glibc 2.39, KVM guest reporting a Ryzen 7 5800X
and 512 KiB L2 per core. The guest did not establish the physical memory type.
Each cell is the median of three runs of `taskset -c 2 ./build-rel/promo_bench 256`.

**Payload bandwidth in GiB/s** counts each byte once. Each run takes the median
of 15 sweeps over eight aligned buffer pairs per method, rotating method order.

| Expert | NT | Regular | Platform memcpy |
| ---: | ---: | ---: | ---: |
| 7 MiB | 18.61 | 11.11 | 10.61 |
| 8 MiB | 18.37 | 10.91 | 10.45 |
| 9 MiB | 18.33 | 10.83 | 10.30 |
| 10 MiB | 18.10 | 10.63 | 10.17 |

**L2 retention probe in ns/load** measures one randomized dependent load per
64-byte line in a separate 256 KiB working set. Each trial times a warm lap,
copies once, then times the first lap after the copy. Lower is better. Each run
uses 45 trials per method and pools warm samples. Choose a probe size in KiB
above L1 and below L2 on the target machine.

| Copy size | Warm | After NT | After regular | After memcpy |
| ---: | ---: | ---: | ---: | ---: |
| 192 KiB control | 2.53 | 3.89 | 5.15 | 5.01 |
| 7 MiB | 2.53 | 7.51 | 7.51 | 7.52 |
| 8 MiB | 2.53 | 7.51 | 7.53 | 7.50 |
| 9 MiB | 2.53 | 7.52 | 7.50 | 7.51 |
| 10 MiB | 2.52 | 7.49 | 7.50 | 7.50 |

Streaming delivered about **1.7×** the regular copy bandwidth. The small control
showed lower probe latency with NT. After full expert copies all three methods
gave similar latency. NT stores reduce destination cache allocation, while source
reads can still displace L2/L3 data. This timing probe cannot establish cache hit rates.
