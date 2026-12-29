# st-gguf-checksum-pipeline

A standalone MIT C++20 library and CLI for streaming ordered Safetensors shards into one little-endian GGUF v3 file and a per-tensor SHA-256 ledger. It has no external library dependencies.

## Build and run

Use CMake 3.20 or later with GCC, Clang or MSVC 19.44. The local build queue uses `oss-build-slot`. Omit that prefix outside the queue.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/st-gguf --target f16 weights.gguf shard-01.safetensors shard-02.safetensors
./build-rel/st_gguf_pipe_bench
```

For ASan and UBSan, configure a separate `build-asan` directory with `-DCMAKE_BUILD_TYPE=Debug -DSTGGUF_SANITIZE=ON` on GCC or Clang. Run the same build and test commands there.

Link the `stgguf` CMake target to call the library. Conversion errors throw exceptions. The result counts replayed tensors separately from newly written tensors and bytes.

```cpp
#include <stgguf/pipeline.hpp>
#include <array>

int main() {
    std::array<std::filesystem::path, 2> shards{"a.safetensors", "b.safetensors"};
    auto result = stgguf::convert(shards, "weights.gguf", {stgguf::Target::q8_0});
    return result.complete ? 0 : 1;
}
```

## Data layout

The default `preserve` target copies F32, F16, BF16, I8 and U8 payloads exactly. Other targets convert only F32 and BF16. Tensor order follows shard order and then increasing payload offset. GGUF dimensions reverse the input dimensions, scalars use one element, and padding is zero to a 32-byte boundary.

| Target | Encoding |
| --- | --- |
| `f16` | IEEE binary16, round to nearest with ties to even |
| `q8_0` | 32 signed bytes preceded by the FP16 scale. Quantization uses the full F32 scale `max(abs(x))/127` and rounds ties away from zero. |
| `mxfp8` | One E8M0 byte followed by 32 E4M3FN bytes. The exponent is `max(-127, floor(log2(peak)) - 8)`, with -127 for zero blocks. Values saturate at ±448 and ties round to even. |

Both block formats require a last dimension divisible by 32 and finite input. Q8_0 rejects scale overflow. GGUF stores Q8_0 natively. U8 and MXFP8 use I8 byte storage, with 33 bytes per 32 logical elements for MXFP8. Readers must use the per-tensor `st.encoding` metadata to interpret these two encodings. Arrays `st.source_dtype` and `st.source_rank` preserve input type and rank. The generic `safetensors` architecture preserves tensor names and supplies no model-specific configuration.

## Audit and restart

`weights.gguf.ndjson` has one JSON object per tensor. Fields include the name, zero-based shard index, input shape, source and output types, absolute file offsets, byte lengths and lowercase FIPS 180-4 SHA-256 hashes. Digests cover payloads only. Each input byte is read once on a fresh run. Unchanged payloads share one digest.

Use one writer per destination and keep the inputs immutable. Add `--stop-after N` to pause after N durable tensors in total. After a pause or crash, repeat the original command with the same paths, order and target, omitting the stop option.

- The converter syncs each padded tensor before appending a hash-chained record to `weights.gguf.convert.ckpt`. It reserves the suffixes `.part`, `.ndjson.part` and `.convert.ckpt.tmp` for temporary files.
- Restart checks shard paths, sizes, modification times, header bytes and target. It verifies the staged GGUF header, hashes and padding, then discards any incomplete record and uncommitted data. It skips committed source payloads. An edit preserving the header, size and modification time can go undetected.
- The GGUF and rebuilt ledger each replace their destination atomically. The checkpoint remains until both renames succeed. Readers should wait for completion before consuming the pair. Restart also handles a crash between renames.
- A mismatched job, corrupt complete record or damaged committed output stops recovery. Preserve the files for diagnosis and use a new output name to start fresh. Hashes provide integrity checks without authenticating the writer.

## Memory and input limits

A compile-time check caps the fixed workspace at 16 MiB. It includes the plan, parser tables, output buffer and one 4 MiB arena reused for headers, verification or payloads. Conversion splits the arena equally between input and output. The hot loop allocates no heap memory. `peak_buffer_bytes` reports the entire reserved workspace. Process RSS also depends on paths, stack, runtime and the calling application.

The parser permits 4,096 shards, 32,768 tensors total, 4 MiB of JSON and 8,192 string metadata entries per shard. Names must be unique, nonempty UTF-8 without NUL and at most 64 bytes. Shapes permit zero to four dimensions with positive extents. Empty archives, unsupported types, invalid JSON, overflow, holes, overlaps and trailing payload bytes are rejected.

## Measurements

Linux x86-64 Release, GCC 13.3. The benchmark generates three 16 MiB shards with twelve F32 tensors in total. Each target runs three times. Throughput divides total input bytes by elapsed conversion time in decimal MB/s. Timing includes hashing, durable checkpoints and publication, excluding input generation.

| Target | MB/s | Median ms per archive | Peak buffer bytes |
| --- | ---: | ---: | ---: |
| preserve | 119.29 | 424.12 | 8,732,688 |
| f16 | 112.49 | 459.97 | 8,732,688 |
| q8_0 | 167.19 | 300.00 | 8,732,688 |
| mxfp8 | 131.05 | 385.12 | 8,732,688 |

Benchmark peak RSS was 8,344 KiB. A separate Release CLI run with a 4 MiB header, 32,768 tensors and 8,192 metadata entries reached a sampled 12,228 KiB peak RSS. All nine CTests passed under GCC Release and Clang 18 ASan/UBSan. They cover digest vectors, numerical encoding, GGUF layout, malformed headers, limits, byte-identical restart, corruption, multi-chunk streaming and allocations.
