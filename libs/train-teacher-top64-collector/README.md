# train-teacher-top64-collector

A standalone C++20 library for offline knowledge distillation. Each TK64 sample preserves the 64 highest-scoring token IDs in rank order, quantized logits, and the full vocabulary's FP64 log partition and omitted probability mass. MIT licensed, with no third-party dependencies.

## Use

Link the CMake target `tk64::tk64`. A writer accepts a file path or a binary output stream, including a stream without seeking.

```cpp
#include <tk64/archive.hpp>

void collect(std::span<const float> logits) {
    tk64::Top64Writer writer("teacher.tk64");
    writer.append(tk64::extract_top64(logits));  // Repeat for each sample.
    writer.finish();

    tk64::Top64Reader reader("teacher.tk64");
    auto view = reader.at(0);          // Borrow compressed bytes in O(1).
    auto sample = view.decode();       // Equivalent to reader.read(0).
    auto p = sample.probabilities();   // p[i] belongs to sample.ids[i].
    auto tail = sample.p_tail;
}
```

- Pass 64 to 2³²−1 FP32 logits. Negative infinity masks a token. At least one value must be finite. NaNs and positive infinity are invalid. Equal scores favor lower IDs.
- For finite nonnegative weights with positive sum, use `extract_probabilities`. It ranks the original weights, stores FP32 log weights, and computes the log total and tail before converting to logs.
- `finish()` writes the final directory and reports I/O errors. Destruction attempts to finish if necessary. A writer buffers one chunk plus eight directory bytes per chunk.
- A reader maps a file or borrows a `std::span<const std::byte>`. Keep the bytes immutable and alive, and keep views within the reader's lifetime. Opening verifies all checksums and offsets in one scan. Record decoding validates bit widths, varints, IDs and score ordering. Malformed data raises `tk64::ArchiveError`.
- Use `while (reader.next(sample))` for streaming. Indexed reads leave the cursor unchanged. `rewind()` resets it. Extraction, view access and decoding valid samples need no heap allocation.

## Selection and accuracy

A fixed 64-entry min-heap gives O(V) time and constant scratch space. On supported x86 CPUs an AVX2 comparison filters eight scores per step against the current threshold. Use `Selection::scalar` or configure with `-DTK64_AVX2=OFF` to disable it.

The full partition uses max-shifted FP64 exponentials and `log1p`. The omitted mass is summed directly between retained IDs to avoid cancellation. Both normalization fields round-trip bit for bit, subject to FP64 precision at extraction. Use `probabilities()` or `log_probabilities()` to normalize the reconstructed head to exactly the intended mass, 1 − p_tail. For KL or JSD, aggregate the student tail over the same omitted IDs. Individual tail logits cannot be recovered.

**KL bound.** The maximum absolute error of a finite decoded logit is ε = 2⁻¹⁴. Masks and ranks are preserved. For original head probabilities normalized to one, let F(t) = log E[exp(t d)] where d is each logit's reconstruction error. Then F″(t) is a variance bounded by ε² since |d| ≤ ε. The head KL is F(1) − F(0) − F′(0) ≤ ε²/2. Multiplying by 1 − p_tail gives the KL with a shared tail bin, at most **1.863 × 10⁻⁹ nats** in exact arithmetic. This bound compares the archive to its uncompressed Top-64 input at temperature one. Use log probabilities when tiny probabilities may underflow.

## TK64 version 1

All integers and IEEE floating-point fields are little-endian. CRC32C uses reflected polynomial 0x82F63B78 and all-one initial and final XORs.

| Section | Layout |
| --- | --- |
| Header | `TK64`, u16 version, u16 K, u32 chunk capacity, CRC32C of preceding 12 bytes |
| Chunks | Up to 64 records each. For n records, n+1 payload-relative u16 offsets including the end, concatenated records, CRC32C of table and payload |
| Record | u32 vocabulary size, FP32 maximum, FP64 logsumexp, FP64 p_tail, ID mode byte, packed IDs, 63 logit gaps |
| Directory and footer | One absolute u64 offset per chunk, u64 sample count, u64 directory position, `END1`, CRC32C covering directory and first 20 footer bytes |

The mode's low seven bits give the ID width (1–32), packed least significant bit first. Bit 7 selects zigzag-coded modular differences from the previous ID, starting at zero, when narrower than absolute IDs. Each score uses a 16-bit distance from the run maximum in steps of 1/8192. Unsigned base-128 varints store differences between consecutive distances. A distance of 65535 introduces an exact FP32 score and resets the base and distance. This handles large gaps, masks and FP32 rounding without accumulating error.

## Build and verify

Use CMake and a C++20 compiler on Linux or Windows. The commands use the workspace's build scheduler. Omit `oss-build-slot` outside this workspace.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/top64_collector_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Debug -DTK64_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For a multi-configuration generator, select Release with `--config Release` on the build and `-C Release` on CTest. The sanitizer option requires GCC or Clang on Linux.

## Release benchmark

Single thread, Linux x86-64, GCC 13.3, AVX2, median of five runs. Extraction processes 256 rows per run from 64 fixed-seed, bell-shaped FP32 rows at V = 131072. Input generation is excluded. The archive repeats those samples through 65,536 records. Throughput counts compressed decimal MB, including indexing and checksums. Writes include close, with no durability barrier. Reads include mapping, verification and full decoding from the filesystem cache.

| Metric | Measured |
| --- | ---: |
| Extraction including normalization | 1,533.11 samples/s |
| Mean time per sample at median throughput | 652.27 µs |
| Archive including all metadata | 259.38 bytes/sample |
| Compression vs. 532-byte sparse FP32 record | 2.05× |
| Compression vs. 524,288-byte dense FP32 logits | 2,021.35× |
| Write and close | 140.67 MB/s |
| Map, verify and decode | 228.10 MB/s |

The eight CTests passed on GCC Release, Clang Release with AVX2 disabled, and Clang Debug with ASan and UBSan. The precision test measured a maximum forward KL of 1.83296 × 10⁻⁹ nats. The allocation test counted zero C++ heap allocations during valid extraction and in-memory reading.
