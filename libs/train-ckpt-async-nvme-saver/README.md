# train-ckpt-async-nvme-saver

A standalone C++20 library for saving host-resident model, adapter and optimizer tensors. It uses two preallocated staging buffers and one I/O thread. Submission validates the views and copies the bytes. Checksums, sequential writes, disk flushes, renames and retention run on the writer.

**The trainer never waits for a free slot or a disk operation.** Copying still costs CPU time and memory bandwidth. If both slots are occupied or another producer is submitting, the call returns `busy` immediately. The caller can skip that step or retry later. An accepted snapshot is never overwritten in the queue.

## Use

Link `ckpt::ckpt` from CMake and include `<ckpt/checkpoint.hpp>`. No third-party packages are needed.

```cpp
#include <ckpt/checkpoint.hpp>

int main() {
    ckpt::AsyncCheckpointSaver saver({
        .directory = "checkpoints", .max_snapshot_bytes = 1 << 20,
        .max_tensors = 16, .keep_last_k = 3
    });
    std::vector<float> weights(4096);
    const std::uint64_t shape[]{64, 64};
    const ckpt::TensorView tensors[]{
        {"adapter.weight", ckpt::DType::f32, shape, std::as_bytes(std::span(weights))}
    };
    const auto status = saver.submit_snapshot({42, 2, 0.125}, tensors);
    if (status == ckpt::SubmitResult::failed) saver.flush(); // Rethrows the writer error.
    if (status != ckpt::SubmitResult::accepted) return 1;

    weights[0] = 1.0f; // Training may reuse every input immediately.
    saver.close();
    auto restored = ckpt::CheckpointLoader::load_latest("checkpoints");
    return restored.metadata.step == 42 ? 0 : 1;
}
```

- `submit_snapshot(step, tensors)` defaults epoch and loss to zero. Keep all views stable during the call. Supply contiguous host bytes, synchronizing device transfers before submission. The saver does no device access or numeric conversion.
- Each slot holds `max_snapshot_bytes` raw bytes plus up to 63 padding bytes per tensor and preallocated metadata. Both buffers are touched at startup. Set `pin_memory = true` to require OS page locking. Construction throws if the process cannot lock both buffers.
- `invalid` covers empty lists, invalid names, types, shapes and byte lengths. `too_large` means the snapshot exceeds a configured bound. `closed` means shutdown has begun. Only `accepted` enqueues a copy.
- `flush()` waits for already published work. `close()` stops submissions, drains and joins. Both surface the first background error, including retention failures after a successful commit. Destruction also drains but cannot report errors.
- Use one writer per directory. Reusing a step replaces that file. Retention keeps the highest `keep_last_k` numeric steps across restarts, counting canonical filenames without rereading their contents. Zero disables pruning. Use increasing steps and keep multiple generations for recovery.
- `CheckpointLoader::load(path)` accepts a committed `.ckpt` file. `load_latest(directory)` scans newest steps first, skipping damaged, unreadable, mismatched or over-budget files. Both throw if no eligible checkpoint can be loaded. Pass `ckpt::LoadLimits{bytes, count}` to bound payload memory and tensor count.

## CKP1 layout

All offsets below are in bytes. Integer metadata and the binary64 loss bits use little endian. Tensor payloads preserve the supplied byte order. Unused fields and alignment gaps must be zero.

| Record | Fields at byte offsets within the record |
| --- | --- |
| 64-byte header | 0 magic `CKP1`, 4 version u16 (1), 6 descriptor size u16 (256), 8 step u64, 16 epoch u64, 24 loss, 32 count u32, 40 total size u64, 48 descriptor table CRC32C u32, 60 CRC32C of bytes 0–59 u32 |
| 256-byte descriptor per tensor | 0 absolute offset u64, 8 length u64, 16 payload CRC32C u32, 20 name length u16, 22 dtype u8, 23 rank u8, 24 up to eight u64 dimensions, 88 up to 128 name bytes |
| Payloads in descriptor order | Raw tensor bytes followed by zero padding to a multiple of 64, including the final tensor. Each CRC covers just the raw bytes. |

There are 1–65,536 descriptors. Names are unique, nonempty and contain no NUL. Type codes 1–12 represent `u8 i8 u16 i16 u32 i32 u64 i64 f16 bf16 f32 f64` in order. Rank zero represents a scalar. A zero dimension requires an empty payload. The loader checks the complete layout and size before allocating tensor data.

The writer flushes and closes `step_0042.ckpt.tmp` before atomic replacement as `step_0042.ckpt` in the same directory. Linux also syncs the directory. Windows uses a write-through move. Choose a filesystem that supports atomic replacement. Temporary files are never candidates for recovery.

## Build and verify

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DCKPT_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
./build-rel/async_ckpt_bench . 6
```

`oss-build-slot` is the workspace build scheduler. Omit the prefix on other hosts. The library targets Linux GCC/Clang and Windows MSVC 19.44. The combined ASan/UBSan option is for Linux. The nine CTests cover CRC32C, wire bytes, exact restoration, bounds, recovery, retention, concurrent submissions, trainer allocations and shutdown.

## Benchmark

`async_ckpt_bench [existing-directory] [rounds]` runs one warmup and then six timed saves by default, retaining two files. It generates deterministic FP32 adapter weights and three planes of optimizer state. Synchronous mode performs the same staging and commit inline. Both modes verify the last checkpoint after timing.

Trainer time is the mean inline save or accepted submission. The saturated benchmark retries every 100 µs on `busy`. Retry time is the additional mean delay if every snapshot must be saved. Sustained throughput divides raw decimal MB by total wall time including retries and final drain.

Measured on Linux x86-64, GCC 13 Release, workspace ext4 filesystem, unpinned buffers, six timed saves per row. These figures describe this filesystem. The underlying drive type was unverified.

| MiB | Mode | Trainer ms | Retry ms | Write MB/s |
| ---: | --- | ---: | ---: | ---: |
| 64 | Sync | 267.93 | 0.00 | 250.47 |
| 64 | Async | 4.56 | 165.70 | 263.65 |
| 128 | Sync | 513.69 | 0.00 | 261.28 |
| 128 | Async | 8.88 | 328.28 | 262.28 |
| 256 | Sync | 1004.83 | 0.00 | 267.14 |
| 256 | Async | 17.20 | 646.38 | 270.90 |

At 256 MiB, a trainer can resume after the 17.20 ms copy. A trainer that must checkpoint every step faster than the writer can persist snapshots will eventually pay the retry delay.

## License

[MIT](LICENSE)
