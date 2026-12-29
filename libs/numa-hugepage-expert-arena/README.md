# numa-hugepage-expert-arena

`numa-hugepage-expert-arena` is a standalone C++20 library for expert-model
weights. It reserves a hard, page-aligned byte ceiling and provides move-only
RAII slots from that backing allocation. The implementation has no third-party
dependencies and is released under the MIT license.

## Platform behavior

On Windows, the arena probes `GetLargePageMinimum`, enables
`SeLockMemoryPrivilege` when possible, and tries `MEM_LARGE_PAGES`. A requested
NUMA node uses `VirtualAllocExNuma`. Any unavailable privilege, huge-page pool,
or NUMA placement falls back to ordinary `VirtualAlloc` pages without failing the
arena solely because huge pages were unavailable.

On Linux, the arena first tries `MAP_HUGETLB` with a 2 MiB page size. If that is
not available, it maps a 2 MiB-aligned range and requests `MADV_HUGEPAGE`. The
reported `AllocationMode` is `HugePage2MiB`, `TransparentHugePage2MiB`, or
`Standard4KiB`. NUMA binding is attempted with the Linux `mbind` system call and
is exposed through `numa_binding_succeeded()`.

`ArenaOptions::max_arena_bytes` is rounded down to a 4 KiB boundary. Every slot
request is rounded up to 4 KiB and is rejected when the remaining capacity cannot
contain it. `ExpertSlot` is move-only, and its destructor returns the range to a
coalescing free list. `view()` and `checked_data()` reject ranges that leave the
slot.

Set `ArenaOptions::fixed_slot_bytes` to select the O(1) fixed-size allocator.
Requests no larger than that rounded slot size receive one fixed-size slot and
are returned to a reserved free-offset stack on release. Leave it at zero for
the variable-size allocator.

## Build and test

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --parallel 1
ctest --test-dir build-release --output-on-failure
```

A sanitizer build can be run with GCC or Clang:

```sh
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined"
cmake --build build-sanitize --parallel 1
ctest --test-dir build-sanitize --output-on-failure
```

## TLB microbenchmark

The benchmark compares a forced 4 KiB mapping with the preferred huge-page
policy. The default is a 512 MiB arena and two million random reads. Use a
smaller run for a quick smoke test, or increase the size to several GiB when the
machine has sufficient memory:

```sh
build-release/bench_hugepage_arena --size-mb=64 --reads=500000 --threads=2
```

Options are `--size-mb`, `--reads`, `--threads`, and `--slot-kb`. Slots must be
4 KiB aligned. Each result reports the achieved page mode, GB/s, and ns/read.
