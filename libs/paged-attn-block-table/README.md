# paged-attn-block-table

MIT-licensed C++20 metadata manager for a fixed pool of paged KV blocks. It uses only the standard library. The caller owns the KV storage and supplies output buffers.

## Build and test

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG"
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_block_table

cmake -S . -B build-sanitized -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=RelWithDebInfo -DPAGED_ATTN_SANITIZE=ON
cmake --build build-sanitized -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitized -j1 --output-on-failure
```

For Visual Studio, configure with `cmake -S . -B build-msvc`, then use `cmake --build build-msvc --config Release -j1` and `ctest --test-dir build-msvc -C Release -j1 --output-on-failure`. The combined sanitizer option supports GCC and Clang.

## Use

Add the project with CMake's `add_subdirectory` and link `paged_attn::block_table`. This example forks a three-token prefix, copies the shared tail, and writes the child's fourth token.

```cpp
#include <paged_attn/block_table.hpp>
#include <algorithm>
#include <array>

int main() {
    using namespace paged_attn;
    BlockTable table({8, 4, 2}); // physical blocks, tokens per block, sequence slots
    std::array<int, 8 * 4> kv{10, 11, 12}; // first allocation is block 0
    if (table.create_seq(0) != Status::ok ||
        table.append_tokens(0, 3).status != Status::ok ||
        table.fork_seq(0, 1) != Status::ok) return 1;

    const auto result = table.append_tokens(1, 1);
    if (result.status != Status::ok) return 1;
    if (result.copy) {
        const auto [src, dst] = *result.copy;
        std::copy_n(kv.begin() + src * 4, 4, kv.begin() + dst * 4);
    }
    std::array<std::int64_t, 1> slots{};
    const std::array ranges{TokenRange{1, 3, 1}};
    if (table.export_slot_mapping(ranges, slots) != Status::ok) return 1;
    kv[static_cast<std::size_t>(slots[0])] = 13;
    return table.verify_invariants() ? 0 : 1;
}
```

- Configuration values must be positive and the block count must fit in `int32_t`. Invalid configurations throw `std::invalid_argument`. IDs are caller-selected slots in `[0, max_sequences)`. Reusing a freed ID gives it a new sequence.
- `fork_seq(src, dst)` shares every block in O(logical blocks). A positive append into a shared partial tail emits exactly one `CowCopyOp`. Apply it before writing new tokens or allowing the source to be reused. Appends preflight both the copy and new blocks. `out_of_blocks` leaves all metadata unchanged. Host allocation failures propagate as exceptions.
- `truncate_seq` only shrinks. It and `free_seq` return blocks to the free stack at zero references. Initial allocation is ascending, and released blocks are reused last-in, first-out.
- `export_block_table_matrix(batch, width, out)` writes row-major `int32_t` block IDs padded with `-1`. `export_slot_mapping(ranges, out)` concatenates zero-based `{seq, start, count}` ranges into `int64_t` slots computed as `physical_block * block_size + offset`. Both validate the entire request before writing. Re-query borrowed sequence and refcount views after mutations.
- `checkpoint()` deep-copies metadata, including free-stack order. `restore(snapshot)` requires a matching configuration, audits the candidate, and swaps it in atomically on success. `verify_invariants()` checks sequence shapes, shared prefixes, refcounts and the free list. Synchronize access externally. Snapshots do not pin or copy KV data, so preserve matching payloads separately.

## Measurements

GCC 13.3, Linux x86-64, Release `-O3`. Median ns/op over 501 timed batches after warmup, with 16,384 blocks and 16 tokens per block. Each parent starts with 32 blocks. Append measures one token over 64 decode steps. Fork measures one temporary child per parent. Matrix export measures the complete batch at width 32. Cleanup is untimed.

| Active parents | append_tokens | fork_seq | export_block_table_matrix |
| ---: | ---: | ---: | ---: |
| 64 | 10.27 | 24.38 | 241.88 |
| 128 | 10.22 | 23.28 | 493.12 |
| 256 | 10.65 | 22.93 | 982.50 |

All seven CTest cases passed in Release and with Clang 18 ASan + UBSan and leak detection. The deterministic 50,000-operation differential test took 0.03 s in Release and 0.18 s with sanitizers. Timings vary by machine.
