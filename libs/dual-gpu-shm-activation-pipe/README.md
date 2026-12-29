# dual-gpu-shm-activation-pipe

`dual-gpu-shm-activation-pipe` is a zero-dependency C++20 shared-memory transport for small hidden-state activations between two worker processes. It provides two lock-free, double-buffered channels in one mapping. The creator is endpoint A and the opener is endpoint B.

The public header is `include/dual_gpu_shm_activation_pipe.hpp`. The implementation uses POSIX `shm_open`/`mmap`/`shm_unlink` on Linux and Win32 `CreateFileMappingA`/`OpenFileMappingA`/`MapViewOfFile` on Windows. POSIX creation with an empty name uses an anonymous shared mapping for in-process use.

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build --output-on-failure -j1
./build/bench_shm_pipe
```

The test suite has nine named CTest cases. It covers the fixed ABI, M=1/4/5/8 BF16-sized payloads, a 100,000-message checksum stress run, header corruption, timeout and orderly shutdown, and a POSIX two-process hard-kill test. The benchmark reports P50, P95, and P99 microsecond round-trip latency for 100,000 51 KiB iterations.

## Usage

```cpp
using namespace dual_gpu_shm;

PipeConfig config{"/activation_pipe", 8U * 5120U * 2U, 2, 250};
PipeStatus status = PipeStatus::IoError;
auto producer = ActivationPipe::create(config, &status); // endpoint A
// Pass config.name to the other worker.
auto consumer = ActivationPipe::open(config, &status);  // endpoint B

Slot write;
if (producer->acquire_write_slot(write) == PipeStatus::Ok) {
    // Fill write.data[0 .. write.size).
    producer->commit_slot(write);
}

Slot read;
if (consumer->acquire_read_slot(read) == PipeStatus::Ok) {
    // Consume read.data[0 .. read.size).
    consumer->release_slot(read);
}
```

`acquire_write_slot` and `acquire_read_slot` borrow a slot without copying. `commit_slot` publishes with release ordering and `release_slot` returns the slot to the producer. Calls poll with `_mm_pause()` followed by yielding and short sleeps. Heartbeats are refreshed by a small internal monitor. A child checks its parent with `OpenProcess` and `WaitForSingleObject` on Windows, and with `getppid` plus `kill(pid, 0)` on POSIX. The configured heartbeat interval is capped at 500 ms. A detected peer death returns `PipeStatus::PeerDead`, sets the shared error code, and makes a named POSIX child unlink the stale object.

The mapping ABI starts with one 448-byte, 64-byte-aligned `ControlHeader` per direction. Each header contains the magic, version, parent PID, slot geometry, separate cache-line atomics for send and acknowledgement sequences, both heartbeat clocks, shutdown, and error state. Both endpoints must use the same slot geometry.

## License

MIT. See `LICENSE`.
