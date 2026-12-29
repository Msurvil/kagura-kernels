# chunked-prefill-mask

A zero-dependency C++20 CPU planner for packed prefill and decode batches. It writes paged KV metadata and a 2D tile grid into caller-owned memory. Only partial tiles consume mask words. Both public operations are allocation-free and use constant scratch space. [MIT license](LICENSE).

## Use

Add the project with CMake's `add_subdirectory` and link `chunked_prefill_mask::chunked_prefill_mask`. The [public header](include/chunked_prefill_mask/prefill_mask.hpp) takes spans. This example uses the repository's [vector-backed storage helper](examples/storage.hpp) to allocate once.

```cpp
#include "examples/storage.hpp"

int main() {
    using namespace chunked_prefill_mask;
    const std::int32_t a[]{7, 1}, b[]{9, 3};
    const Sequence seqs[]{
        {.cached_len = 3, .chunk_len = 2, .doc_id = 10, .block_table = a},
        {.cached_len = 4, .chunk_len = 1, .doc_id = 11, .block_table = b}
    };
    const Batch batch{seqs, 4, {2, 4}}; // Page size, then tile rows and columns
    const auto sizes = measure(batch);
    if (sizes.status != Status::ok) return 1;
    example::Storage out(sizes.layout);
    const auto result = build(batch, out.buffers());
    if (result.status != Status::ok) return 2;
    // cu_q = [0,2,3], cu_k = [0,5,10], positions = [3,4,4], slots = [31,4,12]
    return 0;
}
```

Reuse the buffers directly with `build`. An undersized span returns `Status::insufficient_storage` and the exact required layout. Errors leave outputs unchanged. Keep all output spans disjoint from one another and from inputs.

## Packing and visibility

- Each sequence contributes `chunk_len` queries and `cached_len + chunk_len` keys. Both cumulative arrays start at zero and include the final total. Totals must fit signed 32 bits. Zero-length chunks are valid.
- For new token `j`, the position is `p = cached_len + j`. The 64-bit slot is `block_table[p / page_size] * page_size + p % page_size`. Supply a nonnegative physical page ID for every logical page, including cached pages.
- Sequence boundaries always isolate attention, even for equal labels. Within a sequence, `doc_id` labels position zero. Optional `document_starts` give strictly increasing interior key positions and new labels. Each change starts an isolated run. Positions stay sequence-relative.
- Within the same run, query `p` sees key `k` if `k <= p` or both positions are below `prefix_bidirectional_len`. A positive `sliding_window = W` also requires `k >= p + 1 - W`. This counts self and limits past context even inside the prefix. Both options default to zero.

The grid covers **packed Q × packed K**. Index tiles by `tile_row * layout.tile_cols + tile_col`. Classification considers only in-bounds cells, so consumers must clip edge tiles. The planner uses the union and intersection of visible key intervals to skip dense comparisons.

| Tile kind | Consumer action |
| --- | --- |
| `SKIP_ALL_MASKED` | Skip the tile. |
| `FULL_UNMASKED` | Attend to all in-bounds cells. |
| `PARTIAL_MASKED` | For local cell `(r,c)`, set `i = r * shape.cols + c`. Read `(mask_words[tile.word_offset + i/64] >> (i%64)) & 1`. One means visible. |

Each partial tile occupies `ceil(Br * Bc / 64)` consecutive 64-bit words in grid order. Rows share words when needed. All padding bits are zero.

## Build and verify

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release -j2
ctest --test-dir build/release -j2 --output-on-failure
./build/release/bench_prefill_mask

cmake -S . -B build/sanitize -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all"
cmake --build build/sanitize -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build/sanitize -j2 --output-on-failure
```

For a Visual Studio generator, add `--config Release` to the build and `-C Release` to CTest. The suite checks metadata, invalid inputs, exact tile classes and bits against a dense oracle. The 5,000 seeded cases took 0.17 s with GCC 13.3 and 0.56 s with Clang 18.1 under ASan and UBSan.

## Measured build cost

AMD Ryzen 7 5800X, GCC 13.3 `-O3`, one thread. The [benchmark](bench/bench_prefill_mask.cpp) uses eight ragged prefills, four decodes and 16-token pages. Times are medians of nine samples of repeated checked builds, including metadata and masks with buffers already allocated. Skip percentage is the fraction of the packed grid classified all-masked. GPU execution time depends on the consuming kernel.

| New tokens Q | Keys K | 64×64 µs/batch | 64×64 skip | 16×16 µs/batch | 16×16 skip |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 12,557 | 18.76 | 95.40% | 74.35 | 96.90% |
| 4,096 | 14,605 | 38.26 | 95.32% | 158.78 | 96.15% |
| 8,192 | 18,701 | 75.33 | 94.49% | 405.21 | 95.01% |
| 16,384 | 26,893 | 170.30 | 93.39% | 1,104.11 | 93.69% |
