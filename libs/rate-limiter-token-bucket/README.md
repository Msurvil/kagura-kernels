# rate-limiter-token-bucket

A C++20 static library for LLM admission and fair scheduling. MIT licensed, with only the standard library and platform threads required. Targets MSVC, GCC and Clang on platforms with lock-free 64-bit and pointer atomics.

## Use

Add the project with `add_subdirectory(rate-limiter-token-bucket)` and link your target with `target_link_libraries(app PRIVATE rate_limiter::rate_limiter)`.

```cpp
#include <rate_limiter/rate_limiter.hpp>

int main() {
    using namespace rate_limiter;
    DualRateLimiter gate(60, 120'000); // RPM, TPM
    constexpr auto estimate = 800U;
    const auto decision = gate.try_acquire(estimate, 0);
    if (!decision.allowed) {
        return 1; // Schedule a retry using decision.retry_after_ns.
    }
    constexpr auto actual = 530U;
    if (actual < estimate) {
        gate.refund(estimate - actual, 2 * second);
    }
}
```

Pass **monotonic elapsed nanoseconds** from a common origin, starting near zero. A successful decision has zero delay. A finite delay is the earliest retry assuming no further activity. `Decision::never` signals an oversized charge or invalid time, including an already sealed window. Constructors reject invalid configurations with `std::invalid_argument`.

- **AtomicTokenBucket** starts full. `AtomicTokenBucket bucket({8, 3, 2 * second})` allows an eight-token burst and refills at exactly 1.5 tokens/s. One 64-bit virtual deadline tracks debt. Successful debits and refunds use one CAS, retrying on contention. Refunds clamp at the burst capacity.
- **AtomicSlidingWindowCounter** takes a limit and window duration. It weights the previous count by the fraction of the current window remaining and adds the current count. Two lock-free words hold consecutive windows. This approximates a rolling log. Limits fit in 31 bits and the clock spans 2³² windows.
- **DualRateLimiter** charges one request and the estimate together. Both buckets default to a minute of burst capacity. Pass two `BucketConfig` values to customize them. One pointer CAS publishes both proposed balances, so failed admissions expose neither debit. The gate reuses five inline snapshots and can allocate additional slots under contention. Refund only unused TPM, once per successful generation.
- **DrrFairQueue** takes `{global_cap, per_tenant_cap, base_quantum}` and an optional tenant-to-weight map. `enqueue({tenant_id, request_id, estimated_tokens}, now_ns)` returns false at either cap. `try_dequeue(now_ns)` returns an optional request and wait time. Each active tenant earns quantum × weight per round (default weight 1). FIFO service costs at least one token. Idle tenants lose leftover credit. A mutex protects the queue and `stats()` reports depth, active tenants, rejections, dispatches and total and maximum wait.

Bucket time uses exact integer ratios. Check `max_time_ns()` for the last supported timestamp on a bucket or dual gate. Large refill numerators coprime to the period shorten this range. Admission fails closed past it.

## Build and test

Use CMake 3.21 or newer. The following commands use a single-configuration generator.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_rate_limiter

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DRATE_LIMITER_SANITIZERS=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

The sanitizer option requires GCC or Clang. With a Visual Studio generator, use `--config Release` for the build and `-C Release` for CTest.

## Measured performance

Linux x86-64 VM, GCC 13.3, Release `-O3`. Workers share one limiter, charging one unit at a fixed clock value. Every check succeeds. The table shows the median-throughput trial of five. Latency averages worker time per call, and throughput uses elapsed wall time. Scheduling and contention affect the four-thread results.

| Limiter | 1 thread ns/op | 1 thread M checks/s | 4 threads ns/op | 4 threads M checks/s |
| --- | ---: | ---: | ---: | ---: |
| Token bucket | 3.14 | 318.28 | 285.21 | 13.46 |
| Sliding counter | 5.01 | 199.50 | 250.29 | 13.57 |
| Dual RPM + TPM | 17.01 | 58.79 | 791.88 | 4.71 |
