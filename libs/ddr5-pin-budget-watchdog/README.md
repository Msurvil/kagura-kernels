# ddr5-pin-budget-watchdog

A C++20 host memory watchdog for Linux and Windows. It limits new page locks, routes excess requests to pageable Tier-2.5 storage and tracks both tiers with move-only leases. MIT licensed, with no third-party dependencies.

## Use

Add the source tree with `add_subdirectory(ddr5-pin-budget-watchdog)` and link your target to `ddr5::pin_budget`. Share one watchdog across workers that use the same budget.

```cpp
#include <ddr5/pin_budget.hpp>

int main() {
    ddr5::Watchdog budget({.max_pinned_ratio = 0.20, .min_free_ram_gib = 1.0});
    auto buffer = budget.allocate(64 * 1024);
    if (!buffer) {
        return 1; // Inspect buffer.decision().reason and apply backpressure.
    }
    buffer.data()[0] = std::byte{42};
    return 0; // Releases the mapping and its lease.
}
```

`allocate` takes a fresh sample, charges whole OS pages and uses `mmap` with `mlock` or `VirtualAlloc` with `VirtualLock`. A pin cap, recovery delay or failed lock yields a usable pageable buffer. If the free RAM check fails, the sample is unusable or mapping fails, the buffer is empty. Inspect `decision().tier`, `size()` and `charged_bytes()` for the outcome.

### External allocators

- Call `refresh()` periodically from your control loop. Construction takes the first sample. The default expiry is 1 second. Set `max_sample_age` to zero to disable expiry. Polling leaves the admission mutex available.
- Use `check(bytes)` for a forecast and `acquire(bytes)` for an atomic decision and reservation. Pass the page-rounded footprint. Both use the cached sample and perform no heap allocations. Zero-size and counter-overflow requests are denied.
- A pageable lease only authorizes the fallback tier. For `free_floor`, `probe_failed` or `sample_expired`, defer work or use separately budgeted storage. The lease itself allocates no pages.
- Keep the lease until the external allocation is freed. Call `downgrade()` if pinning fails. Destruction or `reset()` releases the charge once. Leases and buffers can outlive their watchdog. Synchronize access to an individual handle.
- `stats()` reports live bytes and lease counts per tier, the latest sample and pressure state. For deterministic tests, pass a caller-owned `ddr5::MockProbe probe({total, available})` to `Watchdog`, call `probe.set(...)`, then `refresh()`. The probe must outlive the watchdog.

## Watermarks

Each new pin of `n` bytes must satisfy both conditions on a valid sample, with the pressure latch clear.

```text
pinned + n                          <= floor(total * max_pinned_ratio)
pinned + pageable + n + floor_bytes <= available
```

The ratio defaults to 0.25 and uses its exact binary64 value in [0, 1]. The free floor defaults to 1 GiB. GiB thresholds round up to whole bytes. Invalid limits throw `std::invalid_argument`.

Reaching either boundary latches pressure. Pinning resumes when **both** budgets have positive headroom of at least `hysteresis_gib` (default 64 MiB), capped at each budget's maximum. A forecast never changes the latch. A falling sample blocks unsafe new pins and leaves existing leases intact.

Linux uses `MemTotal` and `MemAvailable` from `/proc/meminfo`, falling back to `MemFree` on older kernels. Windows uses `GlobalMemoryStatusEx`. All live reservations count against each sample, even if some are already resident. This conservative policy covers uncommitted leases. Host snapshots cannot guarantee protection against unrelated allocations, OS overcommit or tighter container limits. Inject a `MemoryProbe` for a narrower budget.

## Build and test

Use CMake 3.21+ with GCC, Clang or MSVC. The workspace's `oss-build-slot` wrapper limits concurrent builds. Outside this workspace it can be omitted.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/admission_bench
```

For multi-config generators, add `--config Release` to the build and `-C Release` to CTest. For a Clang sanitizer build, configure a separate Debug tree with `-DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"` and run the tests with `ASAN_OPTIONS=detect_leaks=1`.

## Measured performance

Linux x86-64, AMD Ryzen 7 5800X under KVM, GCC 13.3 Release. One thread bound to CPU 2, one warmup batch and nine measured batches of 1,000,000 operations each. The mock sample stays cached with expiry checks enabled. OS polling and mapping are outside the timing.

| Operation | Median ns/op | Min–max ns/op |
| --- | ---: | ---: |
| `check`, all pinned | 34.55 | 34.36–34.66 |
| `check`, 50% pageable | 34.26 | 27.46–34.50 |
| `acquire` and release, 50% pageable | 33.61 | 33.54–33.66 |

The benchmark verifies tier counts and fails if either check median reaches 100 ns. The separate allocation audit observed zero hot-path allocations over 100,000 iterations. All 17 Linux CTests passed in GCC Release and Clang 18 ASan/UBSan builds with leak detection enabled for the latter.
