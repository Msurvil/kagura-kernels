# win-mapped-doorbell-adaptive-wait

A C++20 single-consumer waiter for a 64-byte mapped host doorbell. The host library
uses only the standard library and CPU intrinsics. The optional CUDA target adds a
system-scope publisher and event hooks for Windows WDDM and other CUDA hosts.
Licensed under MIT.

## Build and verify

Use CMake 3.24+ with a C++20 compiler. With a multi-config generator, add
`--config Release` to the build, use `-C Release` with CTest and run the executables
from the Release subdirectory.

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release -j1
ctest --test-dir build/release -j1 --output-on-failure
./build/release/doorbell_bench
```

CMake checks for CUDA by default. Use a C++20-capable toolkit (CUDA 12+)
for the `sm_86` target, or set `-DDOORBELL_ENABLE_CUDA=OFF` for host only.
On GCC or Clang, run the host suite under ASan and UBSan with

```sh
cmake -S . -B build/asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DDOORBELL_SANITIZERS=ON
cmake --build build/asan -j1
ctest --test-dir build/asan -j1 --output-on-failure
```

## Protocol

Link `doorbell::doorbell`. Use one waiter per consumer and keep the slot alive
until all producers and consumers have finished.

```cpp
#include <doorbell/doorbell.hpp>

doorbell::DoorbellSlot slot;
doorbell::AdaptiveWaiter waiter(slot);
slot.publish(1, 42);  // Host producer, for example on another thread.
if (waiter.wait_until(1, 5000) == doorbell::WaitStatus::Ready) {
    const auto value = slot.payload.load(std::memory_order_relaxed);
    // Consume value before authorizing reuse of the slot.
}
```

The producer stores the payload before releasing the sequence. Every waiter
sequence read is an acquire. A sequence at or past the target succeeds, including
across unsigned wrap. Keep live distances below 2^63 and advance the sequence
on every publication. A skipped target exposes the latest payload. To preserve
each payload, acknowledge consumption before the next write.

## Wait policy

| Stage | Default elapsed time | Action |
| --- | --- | --- |
| 1 | 0–5 µs | Check the sequence and issue a CPU pause. |
| 2 | 5–50 µs | Request C0.2 with TPAUSE for 512 TSC ticks, or issue eight pauses. |
| 3 | 50 µs to budget | Probe every 25 µs when configured. Yield between checks or set `sleep_us`. |
| 4 | Budget expired | Acquire again, probe if still pending, then acquire after the call. |

`WaitConfig::hot_spin_us` and `tpause_us` are absolute stage endpoints.
CPUID leaf 7, subleaf 0, ECX bit 5 gates WAITPKG on x86. Set
`enable_waitpkg=false` to force the fallback. OS policy can shorten TPAUSE.
The timeout is a steady-clock polling budget. Scheduling, callbacks and sleep
granularity can extend elapsed time.

`WaitHooks` accepts a context and two optional allocation-free function pointers.
A pending final probe can trigger one `block_fn` call, which may wait indefinitely.
If it returns pending, the waiter repeats the final probe and acquire. A callback
error yields `ProbeError`. A completed event without the expected sequence yields
`ProtocolError`. Only a sequence acquire authorizes payload consumption.

A publication visible by the last acquire prevents `Timeout`, including one
during a pending probe. A producer can still publish **after** that observation,
even before the caller resumes. Timeout does not cancel outstanding work.

## CUDA and benchmarks

Link `doorbell::cuda` and include `<doorbell/cuda.hpp>`. Construct the slot in
`cudaHostAllocMapped` memory and pass its `cudaHostGetDevicePointer` alias to
`doorbell::gpu::launch_publish` or to a kernel calling `doorbell::gpu::publish` from
`<doorbell/publish.cuh>`. The helper issues `st.relaxed.sys.global.u64` for the
payload and `st.release.sys.global.u64` for the sequence. This assumes coherent
mapped memory and naturally aligned, single-copy 64-bit transfers. Avoid
concurrent CPU and GPU writers. Drain the stream before freeing the slot.

Record an event on the publishing stream after each launch and before waiting.
Pass `doorbell::gpu::event_hooks(event, true)` as the third waiter argument to
enable `cudaEventQuery` and blocking `cudaEventSynchronize` on expiry. Omit
`true` for polling only. Event queries give the driver opportunities to submit
batched work under WDDM. Submission timing remains driver dependent.

Run `doorbell_cuda_bench` on an RTX 3090 as the current CUDA device. It prints
the actual model, warms up 100 iterations and verifies 10,000 measured payloads.
The host benchmark uses a polling producer and measures 100,000 handoffs.
Both report request or launch through observation separately from time spent
inside the waiter. See [the CUDA benchmark](benchmarks/cuda.cpp) for setup.

`diagnostics()` includes every wait outcome, stage entries, successful hits,
probes, blocks, errors and timeouts. Its fixed histogram reports nearest-rank
P50/P95/P99 in nanoseconds using bucket upper bounds capped at the exact maximum.
Bins are exact through 63 ns, then use 32 subdivisions per power of two.
Read or reset diagnostics from the consumer thread between waits.
