# eval-logit-snapshot-codec

`eval-logit-snapshot-codec` is a standalone C++20 library for compact offline logit snapshots. It has no runtime dependencies and keeps the on-read destination in fixed-size storage, so repeated indexed reads do not allocate from the heap.

## Format

The binary format is identified by `LSN1`. A file starts with a versioned header and contains sequential `REC1` records. Each record stores the prompt hash, step index, maximum logit, exact FP64 or FP32 `logsumexp`, residual tail mass, delta-varint token IDs, encoded values, and a CRC32C. An EOF `TOC1` chunk stores sorted `(prompt_id, step_idx, file_offset)` entries. An `END1` footer points to the TOC and has its own CRC32C. The reader checks header, footer, TOC, record bounds, record count, and every record CRC before reporting a file as usable.

Token IDs are strictly increasing and use unsigned delta varints. Values can use `FP32`, IEEE half precision (`FP16`), or per-record delta-fixed16 values relative to `max_logit`. `Top-K` is configurable from 16 through 256 and defaults to 64.

## Basic use

```cpp
#include <fstream>
#include "eval_logit_snapshot_codec/snapshot_codec.hpp"

using namespace eval_logit_snapshot_codec;

WriterOptions options;
options.top_k = 64;
options.value_encoding = ValueEncoding::DeltaFixed16;
options.logsumexp_encoding = LogsumexpEncoding::FP64;

std::ofstream file("snapshots.lsn", std::ios::binary);
SnapshotWriter writer(file, options);
Snapshot sample;
// Fill prompt_id, step_idx, count, token_ids, logits, logsumexp, and tail_mass.
writer.write(sample);
writer.finish();

std::ifstream input("snapshots.lsn", std::ios::binary);
SnapshotReader reader(input);
Snapshot decoded;
if (reader.read_snapshot(sample.prompt_id, sample.step_idx, decoded)) {
  CompareResult metrics = compare_snapshots(sample, decoded);
}
```

`SnapshotReader::read_snapshot` writes into caller-owned `Snapshot` storage. `read_at` provides indexed access by TOC order. `compare_snapshots` returns KL divergence, Jensen-Shannon divergence, Top-1 equality, Top-5 overlap count, and normalized Top-1 and Top-5 scores.

## Build and test

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer'
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure
```

The test suite contains eight focused CTests covering FP32 bit-exact round trips, compact encodings and KL tolerance, CRC and truncation rejection, comparison metrics, Top-K boundaries, deterministic 12-prompt by 9-stage parity, zero-allocation repeated reads, and streaming multi-record indexing.

## Benchmark

The reproducible benchmark uses 10,800 synthetic 64-way snapshots and reports write, read, and compare throughput plus compressed bytes per sample.

Release run in this workspace:

```text
samples=10800 bytes=2829494 bytes/sample=261.99
write samples/sec=284274.20 MB/sec=71.03
read samples/sec=441845.48 MB/sec=110.40
compare samples/sec=107544.47 MB/sec=26.87
```

Run it with `./build-rel/snapshot_codec_bench` after building the Release tree.

## License

MIT. The existing repository license file is retained unchanged.
