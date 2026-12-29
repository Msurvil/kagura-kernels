# sm86-dual-format-moe-cta

A C++20 MoE GEMV library with a CPU reference and an optional single-kernel
CUDA implementation for Ampere `sm_86`. It needs only the standard library
and, for GPU builds, the CUDA toolkit. MIT licensed. See [NOTICE](NOTICE)
for the numerical codebook data.

## Build and verify

Use CMake 3.25+ and a little-endian C++20 host. The default build probes for
CUDA. Pass `-DSM86_DUAL_ENABLE_CUDA=OFF` for an explicit CPU-only build.
With a C++20-capable nvcc (CUDA 12+), CMake also builds the CUDA library,
two GPU tests and GPU benchmark. GPU tests skip without a compatible device.

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --config Release -j1
ctest --test-dir build/release -C Release -j1 --output-on-failure
./build/release/bench_dual_moe_cpu
# With a compatible GPU
./build/release/bench_dual_moe_cuda

# Host ASan + UBSan with GCC or Clang
cmake -S . -B build/san -DCMAKE_BUILD_TYPE=Debug \
  -DSM86_DUAL_ENABLE_CUDA=OFF -DSM86_DUAL_SANITIZERS=ON
cmake --build build/san -j1
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build/san -j1 --output-on-failure
```

For a direct GPU benchmark build on Linux, use the same architecture and
assembler checks as the CUDA library. Spill and local-memory warnings fail the build.

```sh
nvcc -std=c++20 -O3 -arch=sm_86 -Iinclude -Icuda -Isupport \
  --ptxas-options=-v,-warn-spills,-warn-lmem-usage,-Werror \
  cuda/dual_format_moe.cu bench/bench_dual_moe_cuda.cu src/blocks.cpp src/moe.cpp \
  -o build/bench_dual_moe_cuda
```

## Layout and dispatch

Link `sm86_dual` and include `<sm86/moe.hpp>` for CPU use. The optional
`sm86_dual_cuda` target exports `<dual_format_moe.cuh>`. All APIs use namespace
`sm86`. The caller owns the buffers.

* `Problem` holds `tokens` (1–8), `top_k` (1–65535), positive `rows`,
  `columns` (a positive multiple of 256) and `ExpertLayout`. Input is
  FP32 `[tokens, columns]`. Output is FP32 `[tokens, top_k, rows]`,
  one ungated GEMV per route. Buffers must be disjoint.
* `DualSlotTable` wraps a mutable `uint32_t[tokens * top_k]`. Use
  `set(token, rank, {Format::IQ1_S, index})` with a pool-relative index,
  or `set_slot` with an encoded ID. Each expert matrix contains consecutive
  row-major blocks. Strides are even byte counts including optional padding.
  An empty pool can have a null base and zero stride.

| Slot ID `s` | Block for 256 weights | Expert byte address |
| --- | --- | --- |
| `s < n_core` | `BlockIQ2XXS` (66 B) | `core + s * core_expert_stride` |
| `n_core <= s < n_core + n_dynamic` | `BlockIQ1S` (50 B) | `dynamic + (s - n_core) * dyn_expert_stride` |

`plan_tiles` maps grid axes to row tile, rank and token. Four warps per CTA
compute one row each. Every lane reads the same route, so format selection
is uniform. Lanes decode four weights at a time and reduce with warp shuffles.
The kernel writes final route outputs directly. The CPU `gemv` validates the
entire table and buffer sizes before writing. Floating-point reduction order
can differ on GPU.

`quantize` and `dequantize` operate on one block. The quantizers search the
standard grids and group metadata, then refine a shared binary16 scale by
least squares. Encoding is lossy. The wire layout is fixed, while the choice
of best-fit codes can vary across encoders.

## CUDA Graph replay

Allocate device buffers before capture. Align the pools to 2 bytes, input to
16 bytes, and output and slots to 4 bytes. Use a non-default stream and keep
the addresses and dimensions fixed. Here `check` handles CUDA errors and
`pinned_ids` is a span of pinned host slot IDs.

```cpp
sm86::DualFormatGraphRunner runner;
check(runner.capture(problem, device_buffers, stream));
check(runner.update_slots_async(pinned_ids, stream));
check(runner.replay(stream));
check(runner.update_slots_async(next_pinned_ids, stream));
check(runner.replay(stream));
```

Capture records exactly one kernel. Instantiation happens after capture.
Queue any output consumer before the next replay overwrites it. Keep each
host table unchanged through its copy, and the runner and device buffers
alive through completion. A GPU producer can update the same slot buffer
in stream order and omit the host copy. Invalid host updates return
`cudaErrorInvalidValue`. Invalid device slots produce NaNs for that route.
For an existing capture, call `launch_dual_moe` directly on its stream.
