# tier-route-trace-v2-recorder

`tier-route-trace-v2-recorder` is a standalone C++20 library for recording sparse MoE routing events. It has no runtime dependencies and keeps the hot recording path allocation-free and syscall-free.

## Features

- Versioned little-endian `TRV2` files with schema metadata for layers, experts, top-K, and flags.
- Fixed-size SPSC storage. `TraceRecorder::record_event` copies into a preallocated ring slot and returns immediately. A background consumer performs chunk encoding and sink I/O.
- Delta encoded unsigned fields use signed zig-zag varints. Expert IDs are delta encoded per top-K position. Gate weights use unsigned 16-bit fixed point in the range `[0, 65535]`.
- Every header and chunk carries CRC32C and FNV-1a checksums.
- Data chunks stream to a file or `MemorySink`. An EOF index stores chunk offsets, event ranges, and payload lengths.
- `TraceReader` scans a caller-owned byte span without copying. `from_file` provides an owning convenience wrapper. Reader validation rejects bad magic, unsupported versions, truncated chunks, malformed varints, checksum failures, missing EOF indexes, and inconsistent indexes.
- Summary statistics include prefill and decode totals, a per-layer Shannon entropy, and a top-K expert frequency histogram.

The recorder accepts one producer thread. The consumer thread is owned by the recorder. Events rejected because the ring is full or because they violate the schema increment `dropped_events()`.

## Building

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure
```

The sanitizer build uses the same CMake project.

```sh
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer' \
  -DCMAKE_EXE_LINKER_FLAGS='-fsanitize=address,undefined'
oss-build-slot cmake --build build-asan -j1
ASAN_OPTIONS=detect_leaks=1 oss-build-slot ctest --test-dir build-asan --output-on-failure
```

## Minimal use

```cpp
#include "tier_route_trace/trv2.hpp"

using namespace tier_route_trace;

MemorySink sink;
TraceRecorder recorder(Metadata{32, 128, 4, 0}, sink);
const std::uint32_t experts[] = {3, 17, 42, 91};
const float gates[] = {0.52f, 0.24f, 0.16f, 0.08f};
recorder.record_event(Phase::prefill, 0, 7, 0, experts, gates);
recorder.stop();

TraceReader reader(sink.data());
TraceEvent event;
while (reader.next(event)) {
    // consume event
}
```

`stop()` drains the ring, appends the EOF index, and flushes the sink. Call it before destroying an externally owned sink.

## Binary layout

All integer fields are little-endian.

The 32-byte file header contains the four-byte magic `TRV2`, version 2, header size, `num_layers`, `num_experts`, `top_k`, flags, a reserved field, CRC32C, and FNV-1a. The two checksums cover the first 24 bytes.

Each 40-byte chunk header starts with `CHK2`. It stores the chunk type, sequence number, event count, compressed payload length, logical raw length, first event number, CRC32C, and FNV-1a. Data chunks have type 1. The final index chunk has type 2. Index entries are 32 bytes and contain the data sequence, byte offset, first event number, event count, and payload length.

A data event stores one phase byte, zig-zag varints for step, layer, token batch, and each delta expert ID, followed by one little-endian 16-bit gate value per expert. Quantization uses `round(clamp(weight, 0, 1) * 65535)`. Decoding therefore has a maximum absolute error below `1e-4` for finite weights in the supported range.

## Benchmark

The Release benchmark was run with 200,000 events, 32 layers, 128 experts, top-K 4, a 262,144-slot ring, and 4,096-event chunks. The measured output was

- 4.80224 million events per second
- 169.452 MiB/s logical raw input
- 73.3632 MiB/s compressed output
- 37.0 logical raw bytes per event
- 16.019 encoded bytes per event, including file and index overhead
- 50 ns p50 and 150 ns p99 `record_event` latency
- 0 dropped events

Clock source, scheduler load, and compiler settings affect these values.

## Test coverage

Eight CTests cover round-trip bit fidelity, quantization bounds, corruption and truncation handling, SPSC stress, summary statistics, allocation-free recording, schema boundaries, deterministic output, and file-backed reading. Release and AddressSanitizer plus UndefinedBehaviorSanitizer configurations are exercised by the commands above.
