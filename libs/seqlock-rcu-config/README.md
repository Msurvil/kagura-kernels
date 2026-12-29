# seqlock-rcu-config

Header-only C++20, [MIT](LICENSE), standard library only. Use `SeqLock<T>` for
small, trivially copyable settings and `RcuBox<T>` for immutable objects such as
routing tables. Both support concurrent readers and a single writer.

Add `include/` to your include path, or use CMake 3.21+ with `add_subdirectory`
and link `seqlock_rcu::seqlock_rcu`. The headers require always-lock-free
64-bit words and pointers. They target C++20 MSVC, GCC and Clang.

```cpp
#include <seqlock_rcu/qsbr.hpp>
#include <seqlock_rcu/seqlock.hpp>
#include <memory>
#include <vector>

int main() {
    using namespace seqlock_rcu;
    struct Settings { int batch, threads; };
    SeqLock<Settings> settings(Settings{16, 4});
    settings.write({32, 4});
    auto local = settings.read();

    using Routes = std::vector<int>;
    QsbrDomain domain(4);
    RcuBox<Routes> routes(domain, std::make_unique<Routes>(Routes{1, 2}));
    auto reader = domain.register_thread();
    const Routes* old = routes.read(reader);
    routes.update(std::make_unique<Routes>(Routes{3, 4}));
    int route = old->front();       // Still valid after publication.
    reader.quiescent_state();       // All earlier borrows end here.
    domain.collect();
    return local.batch == 32 && route == 1 ? 0 : 1;
}
```

## Concurrency contract

- **SeqLock** allows one writer per instance. Readers perform zero shared
  writes. Each attempt loads an even sequence, copies atomic eight-byte
  words and validates the sequence before forming a `T`. Release/acquire
  fences ensure that observing a later payload store also exposes its
  writer's odd marker or a subsequent sequence. An attempt must span fewer
  than 2^63 writes. `try_read(out)` makes one bounded attempt and leaves
  `out` unchanged on failure. `read()` retries and can stall if a writer is
  preempted or keeps updating. Copying a pointer does not protect its target.
- **QSBR readers** register once per thread. Keep the handle on that thread.
  Registration throws `std::length_error` when all slots are occupied
  (default capacity 64). A wait-free `read(reader)` performs one acquire
  load and may return null for an empty box. Drop every borrow in this
  domain before ticking, unregistering or destroying the handle. A tick
  writes the slot only when the epoch changes. Handle destruction unregisters
  automatically. Use `domain.unregister_thread(reader)` to leave early.
- **One writer per domain** owns all `update`, `collect` and `pending` calls.
  Each update publishes without waiting for readers, scans at most the
  configured slot count and destroys up to eight eligible objects.
  Allocation and user destructors can take unbounded time. A stalled reader
  can grow the retirement queue. Call `collect()` after readers advance or
  exit to reclaim all eligible objects. `pending()` reports the queue size.
  Stop using a box before destroying it. Destroy the domain last.

## Build and test

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_seqlock_rcu

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSEQLOCK_RCU_SANITIZERS=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

The combined ASan/UBSan option uses GCC or Clang. For a multi-config MSVC
generator, pass `--config Release` to the build and `-C Release` to CTest.
The stress tests run four readers against 500,000 seqlock writes and 100,000
QSBR swaps, checking snapshot consistency, version order and exact destruction.

## Measured reader performance

Linux x86-64, four available CPUs, GCC 13.3, `-O3`. Each reader sums all
128 bytes of a hot snapshot with no concurrent writer. Results are medians
of five trials of one million reads per thread after warmup. Registration
is outside the timer. Throughput is the aggregate across four readers.

| Method | One reader (ns/read) | Four readers (M reads/s) |
| --- | ---: | ---: |
| SeqLock | 10.79 | 369.80 |
| RcuBox with a tick per read | 2.17 | 1835.20 |
| std::shared_mutex | 7.01 | 20.06 |

Scheduling and CPU topology affect these numbers. Rerun on the deployment host.
