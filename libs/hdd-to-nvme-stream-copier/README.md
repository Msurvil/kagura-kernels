# hdd-to-nvme-stream-copier

A standalone C++20 library and CLI for copying large, immutable archives. A reader thread, a SHA-256 thread and the calling thread as writer share a ring of four 4 MiB buffers by default. Set `buffer_count` to 2 for double buffering. Each slot starts on a 4096-byte boundary. The steady-state pipeline allocates no heap memory.

## Build and test

Use CMake 3.20 or newer and a C++20 compiler on Linux or Windows. The library needs only the standard library, threads and native filesystem APIs. These commands use the workspace's `oss-build-slot` scheduling wrapper. Omit that prefix on systems without it.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel --config Release -j1
oss-build-slot ctest --test-dir build-rel -C Release --output-on-failure -j1

# Linux ASan and UBSan
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DSTREAMCOPY_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

The eight tests cover SHA-256 vectors and padding, scalar and accelerated parity, files, restart, corruption, buffer geometry, allocations, invalid inputs and injected I/O failures. Multi-configuration generators put executables under the configuration directory.

## Copy and audit

```sh
./build-rel/hdd-to-nvme-stream-copier /cold/model.tar /fast/model.tar
./build-rel/hdd-to-nvme-stream-copier /cold/model.tar /fast/model.tar "$EXPECTED_SHA256"
./build-rel/hdd-to-nvme-stream-copier --verify /fast/model.tar "$EXPECTED_SHA256"
```

Choose either copy command. Supply the archive's trusted 64-digit SHA-256 whenever available, including on retries. The CLI prints the digest on stdout and progress on stderr. Ctrl+C requests a pause at the next checkpoint and returns 130. Repeat the same command to resume. The source stays in place. Publication atomically replaces any existing destination after verification.

The FIPS 180-4 engine uses SHA instructions on supported x86-64 CPUs and portable C++ elsewhere. On a fresh copy the hasher consumes each source buffer once. The writer computes a second SHA-256 over the same memory after successful writes. Both running digests must match at each checkpoint and at completion. An optional trusted digest must match before publication. There is no second file read. Silent changes to stored bytes can escape in-memory verification. Use `--verify` for an independent readback. It exits with status 1 on mismatch or I/O error.

## Checkpoints

Reserve the sibling names `.copy.part`, `.copy.ckpt` and `.copy.ckpt.tmp` appended to the destination. Use one copier per destination in a trusted directory. Keep the source unchanged. The native paths use sequential scan hints on Linux and Windows.

Every 64 MiB and at EOF the writer flushes staged data, flushes a new manifest and atomically replaces the previous manifest. Linux also syncs the parent directory. Windows requests write-through moves. The binary manifest has a 64-byte big-endian header with format tag, source size, file identity, timestamps, checkpoint interval and completed offset. Each completed block adds a 32-byte SHA-256 of the prefix through that block. A final SHA-256 covers the header and records. Manifest updates stream the previous records through fixed scratch space.

Resume checks source metadata and the manifest, hashes only the committed destination prefix to rebuild SHA state, discards any uncommitted tail and seeks directly to the source offset. Keep the checkpoint interval unchanged. Buffer geometry can change. If validation fails, inspect the source and sidecars before moving them aside to restart. The checksums detect accidental damage. Use a trusted digest to establish archive authenticity.

## Library

Link the CMake target `streamcopy` and include `streamcopy/copier.hpp`.

```cpp
#include <streamcopy/copier.hpp>

streamcopy::Result transfer(const std::filesystem::path& source,
                            const std::filesystem::path& destination,
                            std::string_view expected) {
    streamcopy::Options options;
    options.expected_sha256 = streamcopy::parse_digest(expected);
    return streamcopy::StreamCopier(options).copy(source, destination);
}
```

`Options::progress(completed, total, context)` can return false to pause after a durable checkpoint. A paused result has `published == false` and the prefix digest. Errors throw exceptions. `hash_file(path)` performs an explicit audit. `Sha256::digest()` snapshots the state so updates can continue.

## Benchmark

`./build-rel/copier_bench 128 3` generates a deterministic 128 MiB archive and takes the median of three runs per row. Two optional trailing arguments select source and destination directories. Standalone SHA-256 streams from memory. Copy timings include pool setup, both hashes, durable checkpoints and publication. MB/s uses decimal megabytes.

Measured on Linux x86-64 with GCC 13 Release, SHA instructions, four buffers and 64 MiB checkpoints. Both paths used the same workspace filesystem with normal caching. Dedicated HDD and NVMe speeds will vary.

| Operation | Buffer KiB | MB/s | Median ms |
|---|---:|---:|---:|
| SHA-256 in memory | — | 1740.24 | 77.13 |
| Copy + SHA-256 | 256 | 224.94 | 596.68 |
| Copy + SHA-256 | 512 | 223.41 | 600.77 |
| Copy + SHA-256 | 1024 | 212.38 | 631.96 |
| Copy + SHA-256 | 2048 | 220.68 | 608.21 |
| Copy + SHA-256 | 4096 | 219.56 | 611.29 |
| Copy + SHA-256 | 8192 | 211.93 | 633.32 |

MIT licensed. See [LICENSE](LICENSE).
