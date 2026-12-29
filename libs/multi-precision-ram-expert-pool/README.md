# multi-precision-ram-expert-pool

A standalone C++20 CPU pool for routed SwiGLU experts. A single
`run_layer_mixed()` call accepts MXFP4, IQ2_XXS and IQ1_S slots together.
The only runtime requirements are the C++ standard library and OS threading
support. MIT licensed. See [NOTICE](NOTICE) for GGML table attribution.

## Build and check

Use CMake 3.21+ and a C++20 compiler with atomic wait and barrier support.
On x86 use a compiler with AVX-VNNI intrinsics, e.g. GCC 13, Clang 18 or
MSVC 19.44. The build-slot wrapper below is local to this workspace. It can
be omitted on other machines.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel --config Release -j1
oss-build-slot ctest --test-dir build-rel -C Release -j1 --output-on-failure
./build-rel/bench_mixed_expert_pool

oss-build-slot cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMPRAM_SANITIZE=ON
oss-build-slot cmake --build build-san -j1
oss-build-slot ctest --test-dir build-san -j1 --output-on-failure
```

The sanitizer option enables ASan and UBSan together on GCC/Clang. For a
Visual Studio generator use the x64 target and run the benchmark from
`build-rel/Release`. To embed, use `add_subdirectory` and link
`mpram::mpram`. The tests and benchmark default off as a subproject.

## Submit one wave

```cpp
#include <mpram/pool.hpp>
#include <array>

// Construct once. Capacity is three routes and one input token.
mpram::Pool pool({5120, 2304, 3, 1});

bool evaluate(std::span<const float> input, std::span<float> output,
              const void* gate_up[3], const void* down[3]) {
    using namespace mpram;
    const std::array slots{
        ExpertSlotView{Format::MXFP4,   gate_up[0], down[0]},
        ExpertSlotView{Format::IQ2_XXS, gate_up[1], down[1]},
        ExpertSlotView{Format::IQ1_S,   gate_up[2], down[2]}
    };
    pool.begin_round();
    const bool ok = pool.run_layer_mixed(slots, input, output);
    pool.end_round();
    return ok;
}
```

* Input is contiguous finite FP32 `[M,H]`. Each slot selects one zero-based
  `token` (default 0). Output is FP32 `[slots,H]` in submission order.
  Each row is `Down * Q8(SiLU(Gate * Q8(x)) * (Up * Q8(x)))`, with
  elementwise SwiGLU. Apply router coefficients and reductions separately.
* Weights are borrowed, unaligned little-endian bytes. Each row is contiguous.
  `w13` points to `I` Gate rows followed by `I` Up rows of width `H`. For a
  separate Up allocation set `slot.up`. `w2` points to `H` Down rows of width
  `I`. Use `row_bytes(format, width)` to size each row. Keep these allocations
  readable and unchanged until the call returns. Output must be writable
  and disjoint from weights. The pool cannot check raw buffer lengths.
* Both dimensions must be multiples of 32, or 256 for any IQ slot. Invalid
  pool configurations throw. An empty wave, invalid input/output dimensions,
  null weight pointers, unsupported row widths or invalid routes return
  `false` before output writes. Calls on a single pool serialize.
* Each 32-value input group is quantized once using a float scale
  `max(abs(x))/127` and signed bytes, with nearest-even rounding under the
  default FP environment. All slots for that token reuse those bytes.
  Each 32-row Gate/Up tile produces one quantized intermediate group. After
  a worker barrier, Down tiles share that intermediate. All storage is
  reserved at construction. Each phase assigns one initial tile per worker
  when possible, then workers dynamically claim remaining tiles.
  `worker_tiles(id)` reports both counts for the last layer.

## Packed formats and dispatch

| Format | Bytes / weights | Decoding |
| --- | ---: | --- |
| MXFP4 | 17 / 32 | E8M0 scale `2^(e-127)`, E2M1 low nibbles first, high nibbles second |
| IQ2_XXS | 66 / 256 | FP16 d, eight groups of four grid indices and four 7-bit even-parity sign indices. Scale `d * (0.5 + top_nibble) / 4` |
| IQ1_S | 50 / 256 | FP16 d, 32 low index bytes, eight 16-bit headers. Scale `d * (2*ls + 1)`, delta ±1/8 |

In IQ1_S each header stores **12 high bits total**, three for each of
four 11-bit indices into the 2,048-entry signed grid. Bits 12–14 give
`ls` and bit 15 selects a negative delta. The kernel applies delta to
each grid lane before scaling.

Scalar, AVX2/FMA and VEX AVX-VNNI kernels compile separately. Automatic
dispatch checks CPU features and OS YMM state, including CPUID leaf 7,
subleaf 1, EAX bit 4 for VNNI. Use `available(backend)` before forcing
`Config::backend`. Unsupported explicit selections throw. Non-x86 targets
use scalar kernels. The dedicated VNNI test skips on unsupported CPUs.

## Threads and parking

Default affinity selects one eligible logical CPU per physical core. Windows
uses processor groups and EfficiencyClass. Linux uses the calling thread's
affinity mask, SMT sibling lists, Atom CPU lists, core type and capacity when
available. Without hybrid information, cores are treated alike. Set
`reserve_e_cores` to leave E-cores free, `workers` to cap the remaining plan
(P-cores first), or `pin=false` to let the OS schedule the workers.
`pinned_workers()` reports successful bindings.

Use one `begin_round()` across successive layers to wake all workers and
enable bounded TPAUSE (WAITPKG) or PAUSE between calls. Idle workers then
block in `std::atomic::wait`. Both `end_round()` and `park_idle()` immediately
request parking without waiting for acknowledgments or cancelling work.
Calls outside rounds also work. `parked_workers()` is a momentary count.

## Benchmark

`bench_mixed_expert_pool [worker_limit]` uses H=5120, I=2304 and M=1,4,5.
Each case rotates at least 256 MiB of initialized, distinct expert weights
through full two-phase inference. K is routes per token, one in homogeneous
runs and three in mixed runs (one of each format). The median of five
sweeps follows a warm-up sweep. GB/s counts packed weight bytes once per
route divided by elapsed wall time, including dispatch and Q8 conversion.
This is an effective cold-weight rate. Hardware DRAM traffic and cache
residency require separate performance counters. IQ decoding can be
compute-bound. W13/W2 counts workers with completed tiles in each phase.
Wake latency measures a synchronous all-worker `begin_round()` after parking.

Example from a shared four-vCPU Ryzen 7 5800X VM, GCC 13 Release, AVX2,
four pinned workers. Each cell gives **ms/expert / packed GB/s**.

| Format | M=1 | M=4 | M=5 |
| --- | ---: | ---: | ---: |
| MXFP4 | 0.535 / 35.13 | 0.890 / 21.13 | 0.458 / 41.06 |
| IQ2_XXS | 0.646 / 14.12 | 0.597 / 15.29 | 0.613 / 14.89 |
| IQ1_S | 0.717 / 9.64 | 0.677 / 10.21 | 0.672 / 10.28 |
| Mixed | 0.590 / 19.68 | 0.569 / 20.40 | 0.565 / 20.56 |

All four workers participated in both phases. Median wake latency was
57.36 µs. Parked process CPU was 0.004% over 500 ms. Shared-host contention
affected timing across runs, with earlier mixed results as low as 8.2 GB/s.
