# draft-batch-depth-packer

A standalone C++20 library for packing 1–64 sequences with 0–8 drafts each into one flat verification batch. Planning, packing and unpacking use fixed storage and perform no heap allocations. The library prepares host descriptors for fixed CUDA Graph shapes. The caller runs the verifier and owns KV storage.

## Example

Link the CMake target `draft_batch_depth_packer` and include `draft_batch/packer.hpp`.

```cpp
#include "draft_batch/packer.hpp"

int main() {
    using namespace draft_batch;
    const std::array<Token, 2> drafts{40, 41};
    const std::array requests{
        Request{7, 100, drafts, true, 39},
        Request{2,  15, {},    false, 9}
    };
    VerificationBatch batch;
    if (batch.pack(requests, 64) != Status::ok) return 1;

    // Live tokens [39, 40, 41, 9], offsets [0, 3, 4].
    const std::array<std::uint8_t, 4> flags{0, 1, 0, 0};
    std::array<Verdict, 2> results{};
    if (batch.unpack_verdicts(flags, results) != Status::ok) return 2;
    // Sequence 7 retains [39, 40] and rolls back 41. Sequence 2 retains [9].
    return results[0].next_pos == 102 && results[0].kv_rollback_len == 1 &&
           results[1].next_pos == 16 ? 0 : 3;
}
```

## Layout and verdicts

- Each request starts with one unconditional `input_token` at `base_pos`, followed by the retained draft prefix. Set this fifth field to the token awaiting its KV write. It defaults to token ID zero. Non-speculative requests ignore drafts and forecasts.
- `batch.live()` exposes `flat_tokens`, `flat_pos`, `slot_to_req` and `kv_write_slots` of length `batch.size()`. Request `b` occupies `[req_offsets[b], req_offsets[b+1])` in input order. Positions increase by one. The logical KV key is `(uint64_t(seq_id) << 32) | position`. Map it to physical cache storage in the verifier.
- `batch.padded()` extends the four slot arrays to `graph_count() * pad_to()` without changing offsets. The width is the smallest of 4, 8, 16, 32 or 64 that fits the batch up to 64. Larger batches use consecutive 64-slot tiles, up to nine for 576 slots. Keep global offsets and sequence context across tile boundaries. Use budget 64 for a single capture.
- **Mask every** `kv_write_slots[i] == pad_slot` **before any cache or state access.** Padding has owner `no_request` and zero token and position. Only live offsets drive unpacking.
- Pass one flag byte per live or padded slot. The input flag is ignored. Successive nonzero draft flags commit until the first zero in that request. Read the first `committed_count` entries of `committed_tokens`, including the input. A replacement token, if needed, comes from the caller's sampler. For each request, `next_pos = base_pos + committed_count` and `committed_count + kv_rollback_len = 1 + retained_depth`. Trimmed drafts never enter KV.
- Request spans need to live only through packing. Views borrow the batch until its next successful pack. Keep input and output buffers disjoint. Errors leave results unchanged, including on duplicate sequence IDs, invalid lengths, insufficient budget or an unrepresentable 32-bit next position.

## Budgeting

`BatchDepthBudgeter::plan(requests, limit, plan)` previews the depths used by `pack`. The limit counts live slots including one per request. Without a limit, packing retains every active draft. With equal scores the budgeter distributes drafts one per request per round in input order, skipping exhausted sequences.

For a forecast, set `prefix_bps[j]` to the probability in basis points that **all** drafts through index `j` will be accepted. Provide one nonincreasing value per draft in [0, 10000], or leave the span empty for a constant score of 10000. The expected additional commits are the sum of retained prefix probabilities. Each marginal score is multiplied by the request's integer `priority` (default 1). Since scores never increase within a sequence, selecting the largest available score at each step maximizes this weighted sum. Ties favor shorter prefixes, then earlier requests.

## Build and verify

Use CMake 3.20+ and a C++20 compiler. The commands below use the workspace's build scheduler. Omit the `oss-build-slot` prefix on a standalone machine.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/batch_packer_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DDRAFT_BATCH_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For a multi-configuration generator on Windows, add `--config Release` to the build and `-C Release` to CTest. The combined sanitizer configuration targets Linux. Set `BUILD_TESTING=OFF` and `DRAFT_BATCH_BENCHMARK=OFF` to build only the library.

## Benchmark

The benchmark sweeps every B from 1 through 32. Each size cycles through 36 prebuilt batches with depths `(sample + 5 * request_index) % 9` and deterministic flag bytes. It measures host pack plus unpack, including budgeting. Each result is the median of seven trials of 4,608 batches after warmup. Efficiency is total live slots divided by total padded slots. Throughput counts live slots.

Selected Release measurements on Linux x86-64 with GCC 13.3 and a Ryzen 7 5800X follow. Full keeps all drafts. Cap64 limits each batch to 64 live slots. The run produced checksum `557942970`.

| B | Full ns/batch | Full Mslots/s | Full efficiency | Cap64 ns/batch | Cap64 Mslots/s | Cap64 efficiency |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 35.0 | 142.83 | 70.31% | 34.8 | 143.52 | 70.31% |
| 4 | 105.0 | 190.54 | 70.31% | 110.6 | 180.75 | 70.31% |
| 8 | 167.6 | 238.65 | 62.50% | 168.5 | 237.35 | 62.50% |
| 12 | 227.1 | 264.21 | 84.38% | 225.3 | 265.35 | 93.40% |
| 13 | 278.8 | 233.17 | 65.29% | 271.6 | 231.95 | 98.44% |
| 16 | 392.1 | 204.04 | 62.50% | 431.7 | 148.25 | 100.00% |
| 24 | 488.3 | 245.74 | 93.75% | 443.6 | 144.27 | 100.00% |
| 32 | 759.3 | 210.71 | 83.33% | 596.9 | 107.22 | 100.00% |

At B = 32 the full workload averaged 160 live slots per batch. The cap reduced that to 64, filling one graph exactly.

## License

[MIT](LICENSE).
