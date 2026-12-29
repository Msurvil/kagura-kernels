# win-working-set-safe-flusher

A standalone C++20 library for relieving memory pressure one registered range at a time.
It makes no process-wide trim calls. Hot compute and Tier-2 expert pools never reach
the native backend, even at critical pressure. The OS still controls physical residency.

## Integration

Link the CMake target `wsf::wsf`. Keep one registry and flusher alive across samples.
This example accepts two existing, page-aligned mappings and returns the scan report.

```cpp
#include <wsf/flusher.hpp>

std::optional<wsf::ScanReport> example(void* experts, void* workspace, std::size_t length) {
    constexpr std::uint64_t MiB = 1024 * 1024;
    wsf::RegionRegistry regions(2);
    auto pool = regions.add(experts, length, wsf::RegionClass::Tier2ExpertPool, 0);
    auto scratch = regions.add(workspace, length, wsf::RegionClass::ScratchArena, 0);
    if (!pool || !scratch) return std::nullopt;
    wsf::TargetedFlusher flusher(regions, {
        .critical_bytes = 256 * MiB, .low_bytes = 512 * MiB, .recovery_bytes = 768 * MiB,
        .cold_epochs = 4, .cooldown_epochs = 3
    });
    if (!regions.touch(*scratch, 2) || !regions.touch(*pool, 6)) return std::nullopt;
    auto available = wsf::host_free_bytes();
    if (!available) return std::nullopt;
    return flusher.poll(*available, 6);
}
```

The caller owns the mappings and serializes accesses, metadata changes and scans.
Use a single nondecreasing epoch for all regions. Call `touch` on each use and keep
in-use regions current. The controller cannot detect unreported accesses. Check
registration and sample results before polling. A missing free-memory sample is
not a zero-byte reading. Linux reports free RAM and Windows reports available
physical memory. Callers can also supply a memory budget directly.

- Both address and length must be nonzero multiples of `wsf::page_size()`. Registration
  rejects overlap, address overflow, invalid classes, stale epochs and exhausted capacity.
- Tags are immutable. Protected entries remain reserved for the registry's lifetime.
  Remove other entries before unmapping or repurposing their storage. IDs are scoped to
  their originating registry and expire on removal.
- Use shared file views for `ColdMappedFile`. Only designate disposable, private,
  writable anonymous pages as `ScratchArena`. Reinitialize scratch before reuse.
- Construction allocates fixed metadata. Registration and scans take O(capacity) time.
  Access updates, lookup and pressure decisions take O(1). These paths allocate no
  heap storage. Custom `Backend` callbacks must be synchronous and non-reentrant.

## Pressure and operations

Configure `0 < critical < low < recovery` in bytes and a positive cold age.
Below low, pressure stays active until free bytes reach recovery. Critical actions
require a sample strictly below critical. An admitted scan starts the cooldown,
including an empty scan. Escalation from low to critical can bypass that cooldown once.
Set the cooldown to zero to allow a scan on every pressure sample.

Only ranges idle for at least `cold_epochs` qualify. Successful operations are
suppressed until the next access, except that a cooled file can receive one critical
release. Failures remain eligible for retry. The report counts successful byte ranges
and exposes failures with the last status and OS error code. Processed bytes do not
measure physical memory reclaimed.

| Operation | Linux | Windows |
| --- | --- | --- |
| Low, cold file | `msync(MS_SYNC)` then `MADV_COLD` | `FlushViewOfFile` |
| Critical, cold file | `msync(MS_SYNC)` then `MADV_DONTNEED` | `FlushViewOfFile` |
| Critical, cold scratch | `MADV_DONTNEED` | `DiscardVirtualMemory` on committed private read/write memory |
| Explicit `prefetch(id, epoch)` for a file | `MADV_WILLNEED` | `PrefetchVirtualMemory` |

Prefetch records imminent use even if the hint fails. Windows functions are resolved
at runtime. Missing functions return `Unsupported`. File writeback does not guarantee
eviction or durable storage. A failed Linux advice call can follow a successful sync.

## Build and verify

The library has no third-party dependencies. The commands use the workspace build
scheduler. Omit the `oss-build-slot` prefix outside this workspace.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/flusher_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=clang++-18 -DWSF_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

For multi-configuration generators, add `--config Release` to the build and
`-C Release` to CTest. The eight tests include native mappings, a recording backend,
allocation counters and a scalar page-by-page simulator oracle.

## Release measurements

Linux x86-64, 4,096-byte pages, GCC 13.3. Each timing is the median of nine
samples after one warmup. The policy loop makes one million decisions per sample.
Native timings cover one critical poll of a 4 MiB region dirtied before timing.
Temporary-file storage and host load affect these measurements.

| Measurement | Result |
| --- | ---: |
| Pressure decision | 2.88 ns |
| File sync and release | 2,936.52 µs/MiB |
| Scratch discard | 49.63 µs/MiB |

`wsf::simulate` models four initially resident 64-page pools over a caller-supplied
trace. Each step samples pressure before referencing its page masks. The global
model evicts every resident page on each admitted scan. The targeted model uses the
real flusher with an in-memory backend and evicts only on critical release. Each
absent page reference counts as one soft fault and restores residency.

On the benchmark's 4,096-step trace, simulated faults fell from **35,824 to 2,048**
with **33,776 prevented (94.28%)**. Tier-2 resident hits rose from **57.84% to 100%**.
These are model results. The benchmark never purges the host working set.

Licensed under the [MIT license](LICENSE).
