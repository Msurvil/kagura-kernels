# ngram-mxfp8-row-repacker

A standalone C++20 library and CLI for lossless external MXFP8 tables. MXR1 puts
each row's E4M3 codes and E8M0 scales together so a lookup needs one positioned
read. Conversion copies bytes without decoding, rounding or changing special
values. The library requires only the standard library and native file APIs.

## Build and test

Use CMake 3.20 or newer with GCC, Clang or MSVC 19.44. The commands use this
workspace's build scheduler. Omit the `oss-build-slot` prefix elsewhere.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMXR_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

Use `--config Release` for multi-configuration builds and `-C Release` for their
tests. The combined ASan/UBSan option targets GCC and Clang. On x86-64, runtime
checks enable hardware CRC32C and optional AVX2 code copies. Configure with
`-DMXR_PORTABLE=ON` to exercise the portable paths.

## Convert and read

```sh
build-rel/mxr-tool pack codes.bin scales.bin table.mxr 131072 1024 64
build-rel/mxr-tool verify table.mxr
build-rel/mxr-tool unpack table.mxr restored.codes restored.scales
# Two regions of one file, with byte offsets and resumable staging
build-rel/mxr-tool pack tensors.bin tensors.bin table.mxr 1024 512 4096 128 524416 --resume
```

Packing takes `CODES SCALES MXR ROWS DIM [ALIGN [CODE_OFFSET SCALE_OFFSET]] [--resume]`.
The dimension D must be a positive multiple of 32. V may be zero. Each region
must contain at least V × D or V × (D / 32) bytes from its offset. Trailing
bytes are ignored.

Link the `mxr::mxr` CMake target after `add_subdirectory`. Keep the input alive
and unchanged while reading. Both spans returned by `read_row` borrow the buffer.

```cpp
#include <mxr/repacker.hpp>
#include <vector>

void example() {
    mxr::RowRepacker repacker;
    repacker.pack_files({"codes.bin"}, {"scales.bin"}, "table.mxr", {131072, 1024});
    mxr::FileSource file("table.mxr");
    mxr::RowReader reader(file);
    std::vector<std::byte> buffer(1 << 20);
    reader.verify(buffer);  // Optional full scan, needs at least one stride.
    auto row = reader.read_row(42, buffer);  // 1024 codes and 32 scales.
    (void)row;
    repacker.unpack_files("table.mxr", "out.codes", "out.scales");
}
```

The reader checks the header and file length on open. A lookup reads exactly
D + D / 32 bytes with one `Source::read_at` call. Native adapters retry interrupted
or short transfers. Full verification checks zero padding and the payload CRC.
A single lookup cannot verify a whole-table checksum.

## MXR1 disk layout

All integers are unsigned and little-endian. The header is exactly 64 bytes.

| Offset | Bytes | Meaning |
|---:|---:|---|
| 0 | 4 | ASCII `MXR1` |
| 4, 6 | 2 each | Version 1, header length 64 |
| 8 | 8 | Number of rows V |
| 16, 20 | 4 each | Row dimension D, group size 32 |
| 24 | 8 | Row stride S, rounded up from D + D / 32 to alignment A |
| 32, 36 | 4 each | A = 64 or 4096, payload CRC32C |
| 40 | 8 | Payload offset A |
| 48 | 8 | Optional metadata offset A + V × S, or zero if absent |
| 56 | 4 | Metadata length in bytes |
| 60 | 4 | CRC32C over bytes 0 through 59 |

Row i starts at A + i × S with `[D codes | D / 32 scales | zero padding]`.
Bytes between the header and the first row are zero. The payload CRC covers
all V × S bytes including row padding. CRC32C uses reflected polynomial
`0x82F63B78` and initial/final XOR `0xFFFFFFFF`. Optional opaque
`PackOptions::metadata` ends at EOF and is outside both checksums.
Read it with `FileSource::read_at` using the recorded offset and length.

## Streaming and failures

- One reusable worker prefetches into one bank while the caller converts and
  writes the other. The workspace defaults to 8 MiB and is capped at 16 MiB.
  Each bank must fit at least D + D / 32 + S bytes. Workspace size, thread
  count and control storage are independent of V. Use one operation per instance.
- The direct `pack` and `unpack` APIs take custom `Source` and `Sink` objects.
  Transfers must complete or throw. Use disjoint input and output storage.
  Direct sinks may contain partial results after exceptions.
- File APIs stage beside the destination, flush and replace by rename. Unpack
  validates the full payload before publishing either file. Each replacement
  is atomic individually. A failure during the second rename can leave a mixed pair.
- `PackMode::resumable` reserves `<destination>.part`. A short input saves
  complete rows and throws, preserving the published file. Restore the source
  and rerun with the same shape and options. The repacker compares every saved
  row against both inputs, rebuilds the CRC, overwrites any incomplete row and
  reports `rows_reused`. A damaged header or mismatched prefix fails closed.
  Move aside an incompatible partial file before restarting.

## Verification and measurements

Eight CTests cover the binary layout, bit parity, row offsets and read counts,
fault injection, file publication, resume, allocations and streaming. The
streaming test generates 524,289 rows at D = 4096 in both directions, checking
alternating buffers within 4 MiB. The allocation test counts C++ heap allocations
on both threads after setup with preallocated mock storage.

Run `build-rel/repacker_bench [rows [dim [probes [alignment]]]]`. Each result
is the median of three passes with deterministic files and the same pseudorandom
row sequence. Throughput counts logical input bytes in decimal GB and includes
checksum, flush and publication. Random timings follow a verification scan with no cache eviction. Counts measure
positioned read requests at the source interface, excluding open and verification.
Physical storage traffic depends on caching and filesystem behavior.

Measured on Linux x86-64 with GCC 13.3 Release, V = 131,072, D = 1024,
100,000 lookups per pass and an 8 MiB workspace.

| Alignment | Stride | Pack GB/s | Split µs/row | MXR1 µs/row | Split / MXR1 reads |
|---:|---:|---:|---:|---:|---:|
| 64 B | 1088 B | 0.237 | 1.710 | 0.971 | 200,000 / 100,000 |
| 4096 B | 4096 B | 0.061 | 1.919 | 6.477 | 200,000 / 100,000 |

The 4 KiB layout used 3.76 times the payload space for this dimension and
was slower on this host despite halving the request count. Benchmark both
alignments on the intended storage before choosing page alignment.

## License

MIT. See [LICENSE](LICENSE).
