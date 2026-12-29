# mpmc-bounded-queue

Header-only C++20 bounded FIFO for multiple producers and consumers. The queue
allocates its ring once and uses only the standard library and CPU intrinsics.
Licensed under [MIT](LICENSE).

Add `include/` to your include path, or use CMake's `add_subdirectory` and link
`mpmc::bounded_queue`. The target requires lock-free 64-bit atomics.

```cpp
#include <mpmc/bounded_queue.hpp>

int main() {
    mpmc::bounded_queue<int> queue(1024);
    if (!queue.emplace(42)) return 1;
    int value = 0;
    return queue.try_pop(value) && value == 42 ? 0 : 1;
}
```

## Contract

- Capacity must be a power of two from 2 to less than 2⁶³. Invalid capacities
  throw `std::invalid_argument`. Stop all users before destruction. The queue
  destroys any remaining items.
- `emplace(args...)`, `try_push(value)` and `try_pop(out)` return success.
  Failure leaves inputs and outputs untouched. Construction, move assignment
  into an existing output, and destruction must each be nonthrowing when used.
  Move-only values such as `std::unique_ptr<int>` are supported. The queue
  never needs to default-construct an element.
- `try_push_batch(ptr, count)` and `try_pop_batch(ptr, count)` return the number
  transferred. They reserve a ready prefix with one successful CAS, then publish
  or recycle slots individually. Mutable inputs move, const inputs copy. The
  unprocessed suffix stays untouched.
- `push_spin(value, attempts, &cancel)` and `pop_spin(out, attempts, &cancel)`
  check an optional `std::atomic_bool` before each attempt. Zero attempts fail
  immediately. On x86, retries use 1 to 64 exponentially increasing pauses,
  then yield. Other architectures yield immediately.
- `approx_size()`, `empty()` and `full()` are snapshots of reservations. Use
  the operation's return value to decide whether to retry.

## Concurrency

Each cursor and slot sequence occupies a separate 64-byte line. A slot for a
64-bit value takes 128 bytes. Relaxed cursor CAS assigns tickets. Acquire loads
and release stores on the sequence transfer ownership of the payload. Ticket
`p` expects sequence `p` to write, `p + 1` to read, then `p + capacity` to reuse.
The generation distinguishes successive visits to a slot. No operation should
span 2⁶³ ticket advances.

This Vyukov-style design uses lock-free atomics without mutexes.
A thread paused after reserving a ticket can block FIFO
progress at that slot. A try operation can therefore fail transiently even
when a later ticket is ready. The queue has no formal lock-free progress guarantee.

## Build and test

Use CMake 3.21+ with a C++20 compiler. For MSVC use `--config Release` when
building and `-C Release` with CTest. Combined sanitizers require GCC or Clang
with Unix-style flags.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_mpmc_queue

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMPMC_ENABLE_SANITIZERS=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

CTest covers FIFO, 100,000 fill/drain cycles, lifetimes, partial batches,
cancellation and paused reservations. Each of 1P1C, 4P1C, 1P4C and 4P4C transfers
one million distinct tags per run in both single and mixed modes. The tests
check integrity, per-producer order and exactly-once delivery.

## Release benchmark

GCC 13.3 `-O3`, Linux x86-64, AMD Ryzen 7 5800X, four virtual CPUs. Median by
throughput of three runs with 8 million 64-bit transfers each, capacity 4096.
Each item counts once on push and once on pop. Wall ns/op divides total wall
time by operations. Worker ns/op averages time per item operation across workers,
including retries and scheduling delays. Results depend on hardware and load.

| Threads | Mode | M ops/s | Wall ns/op | Worker ns/op |
|---|---|---:|---:|---:|
| 1P1C | Single | 341.82 | 2.93 | 5.85 |
| 1P1C | Batch 8 | 414.16 | 2.41 | 4.83 |
| 2P2C | Single | 46.71 | 21.41 | 85.42 |
| 2P2C | Batch 8 | 200.87 | 4.98 | 19.61 |
| 4P4C | Single | 44.35 | 22.55 | 150.36 |
| 4P4C | Batch 8 | 231.39 | 4.32 | 26.31 |
