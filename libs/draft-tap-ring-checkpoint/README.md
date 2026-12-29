# draft-tap-ring-checkpoint

`draft-tap-ring-checkpoint` is a standalone C++20 library for speculative draft heads that consume tapped hidden representations from several target-model layers. Tap values are stored as opaque 16-bit words, so callers can pass FP16 or BF16 bit patterns without a conversion or an external runtime.

## Features

- Fixed-capacity multi-layer tap ring with O(1) push and exact rejection rewind.
- Mirrored ring storage makes the latest `M` complete frames available as one zero-copy `std::span` even after wrap-around.
- Incremental turn checkpoints record append and rewind deltas relative to the most recently created or restored turn.
- Tap frames are deduplicated by CRC32C plus an exact word comparison.
- Checkpoints use an LRU store with a strict byte budget. Evicted turns report an `std::out_of_range` error on restore.
- No allocation occurs in `TapRing::push`, `TapRing::rewind`, or `TapRing::latest` after construction.

## Layout

- `include/draft_tap_ring/tap_ring.hpp` contains the public API.
- `src/tap_ring.cpp` contains the implementation.
- `tests/` contains eight focused CTest executables.
- `bench/tap_ring_bench.cpp` contains the reproducible throughput benchmark.

## Build and test

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure
```

The sanitizer configuration uses the same source and test commands.

```sh
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined"
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure
```

## Minimal use

```cpp
#include "draft_tap_ring/tap_ring.hpp"

using draft_tap::TapRingCheckpoint;
using draft_tap::quantized_word;

TapRingCheckpoint taps(64, 4, 5120);
std::vector<quantized_word> frame(taps.frame_width());

taps.push(frame);
taps.create_checkpoint(100);
// Draft verification can append frames and reject a suffix.
taps.rewind(1);
taps.restore_checkpoint(100);
std::span<const quantized_word> recent = taps.latest(1);
```

`latest(M)` returns `M * num_taps * hidden_dim` words in oldest-to-newest order. The span is invalidated by the next mutation of the ring.

## Benchmark result

The Release benchmark was run on this checkout with `D = 5120`, `num_taps = 4`, and a 64-frame ring. The measured output was as follows.

```text
push_ns=19798.15
rewind_push_ns=19219.76
checkpoint_save_MBps=4.41
checkpoint_restore_MBps=395.38
```

The save rate includes frame copying, CRC32C lookup, and checkpoint metadata insertion. The restore rate includes rebuilding the ring from the checkpoint's content-addressed frame blocks.
