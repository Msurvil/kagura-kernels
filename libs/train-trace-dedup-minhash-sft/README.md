# train-trace-dedup-minhash-sft

A standalone MIT C++20 library for deduplicating coding trajectories and assigning whole groups to train, validation or test. It uses only the standard library.

## Use

Link the CMake target `trace_dedup::trace_dedup`. Pass the complete corpus in one call so the splitter sees links across all source files.

```cpp
#include <trace_dedup/splitter.hpp>
#include <iostream>

int main() {
    using namespace trace_dedup;
    const Trace input[] = {
        {"a", "return x+1; // draft", 0.5, "repo-1", "task-A"},
        {"b", "return x + 1;",        0.9, "repo-2", "task-A"},
        {"c", "return y * 2;",        0.7, "repo-1", "task-B"}
    };
    Config config;
    config.shingling = {5, Unit::token};
    config.threshold = 0.80;
    const auto result = ClusterSplitter(config, {90, 5, 5, 42}).split(input);
    for (auto i : result.representatives) {
        std::cout << input[i].id << ' ' << static_cast<int>(result.partition[i]) << '\n';
    }
}
```

Here `b` wins over `a`. Trace `c` survives and shares their partition through the project on `a`. Partition values are train (0), validation (1) and test (2).

- `Trace` borrows its strings for the call. IDs must be unique and nonempty, and scores must be finite. Results contain input indices. `exact_of` and `cluster_of` map every input to its winning index. The highest score wins, with ties going to the lexicographically first ID.
- `Deduplicator(config).detect(input)` returns detection alone. Both entry points accept an optional callback for each verified pair of distinct exact representatives, with its Jaccard score and source.
- `ClusterSplitter` unions duplicate components with shared nonempty project or prompt keys, including keys from discarded members. The two key namespaces are separate. It hashes each group's least ID with the split seed and assigns by relative integer weights. At least one weight must be positive. Weights give expected proportions, and large groups can skew the realized sizes. Input order does not affect winners or placement.

## Matching and leakage

1. Normalize into space-separated tokens while preserving quoted content. The default `Comments::mixed` strips `//`, `/* ... */` and `#` comments. Use `slash` to preserve preprocessor directives, `hash` to preserve floor division or `none` to retain comments. This lexical policy ignores indentation and has no language-specific parsing. Exact matches require equal normalized bytes after a 64-bit hash lookup and SHA-256 tie-break.
2. Form sets of 64-bit rolling shingle keys over normalized tokens or bytes. The default is five tokens. A nonempty input shorter than positive `k` contributes one key. Two empty inputs have Jaccard 1. An empty and a nonempty input have Jaccard 0.
3. Compute 128 seeded minima using `(a*x + b) mod 4294967291` on shingle keys reduced modulo that prime. The default 32 bands of 4 rows can be changed when the product remains 128. LSH candidates undergo exact set Jaccard verification. Signature agreement is an estimate and can be biased on sequential integers.
4. Recover missed pairs by indexing rare shingles first under a common ordering. For a set of size `n`, let `m` be the least integer with `m/n >= threshold`. A qualifying pair shares at least `m` keys from this set, so its first shared key must lie in the first `n - m + 1` positions of each set. This covers every qualifying pair even if no band matches. The threshold is inclusive in `(0, 1]`.
5. Union verified pairs transitively. No component or project/prompt group can cross partitions within a call. This guarantee concerns the configured shingle sets and supplied keys. Shingle hashes can collide, and semantic copies below the threshold can go undetected.

`normalize_into`, `shingles_into`, hashing, signature generation and Jaccard use no heap on valid inputs with sufficient caller storage. Allow twice the input byte count in characters for normalization and one `Shingle` per normalized byte for windows. Batch detection allocates storage for normalized text, shingle sets and posting lists. Dense candidate sets can take quadratic time.

## Build and verify

The commands use the repository's build-slot wrapper. Outside this environment, run the same CMake and CTest commands without that prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DTRACE_DEDUP_SANITIZE=ON -DCMAKE_CXX_COMPILER=clang++-18
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
./build-rel/dedup_minhash_bench
```

For multi-configuration generators use `--config Release` when building and `-C Release` with CTest. Disable the test and benchmark targets with `-DBUILD_TESTING=OFF -DTRACE_DEDUP_BENCH=OFF`.

## Measured results

Linux Release, GCC 13.3, default parameters, single thread. The benchmark mutates identifiers and formatting in 2,048 families of five generated functions. It times detection and splitting, excluding corpus generation and the leakage audit. The table reports the median elapsed run of five, using decimal MB.

| Metric | Result |
| --- | ---: |
| Input | 10,240 traces, 6.645 MB |
| Elapsed and throughput | 349.897 ms, 18.991 MB/s |
| LSH indexing, probes and verification, excluding signatures | 22.764 ms, 2.779 µs per unique trace |
| Exact duplicates removed | 2,048 |
| LSH candidates / verified pairs | 12,175 / 6,144 |
| Additional prefix candidates / verified pairs | 113 / 0 |
| Duplicate clusters / largest size | 4,096 / 4 |
| Placement groups / observed leaks | 1,024 / 0 |
| Kept train / validation / test | 3,644 / 244 / 208 |

On a separate 256-trace sample without exact copies, brute force compared literal five-token windows for all 32,640 pairs. LSH proposed 377 pairs and found all 192 positives (50.9% candidate precision, 100% recall). Verification retained exactly those 192 pairs (100% precision). There were zero component disagreements and zero split leaks. The tests also force band misses and check recovery against brute force.
