# data-code-fim-generator

A standalone MIT C++20 library for chunking UTF-8 source and streaming Fill-in-the-Middle training examples. It uses only the standard library. Add this directory with `add_subdirectory` and link your target to `fim::generator`.

## Stream examples

```cpp
#include <data_code_fim_generator/fim.hpp>
#include <iostream>

int main() {
  namespace fim = data_code_fim;
  fim::GeneratorConfig cfg;
  cfg.seed = 42;
  cfg.fim_rate = 0.75;
  cfg.psm_ratio = 3;
  cfg.spm_ratio = 1;
  cfg.middle_distribution = fim::MiddleDistribution::Uniform;
  cfg.max_middle_len = 32;
  cfg.max_context_files = 1;
  fim::RepositoryGenerator repo({
      {"math.py", "def twice(x):\n    return x * 2\n"},
      {"math.ts", "function twice(x: number) { return x * 2; }\n"}}, cfg);

  fim::FimSampleView row;
  for (int trial = 0; trial < 1000; ++trial) {
    if (repo.next(row)) fim::write_jsonl(std::cout, row);
  }
  repo.stats().write_json(std::cerr);
  std::cerr << '\n';
}
```

Each `next` call makes one trial. An empty target or a rate miss returns `false` and leaves the output unchanged. Success assigns a zero-based sample ID. `reset()` replays the SplitMix64 sequence and clears repository statistics.

`RepositoryGenerator` owns its files and visits them in input order, wrapping at the end. Each file gets a distinct seed. Optional context walks backwards from the target, wrapping once and skipping files that do not fit. `max_context_files` defaults to zero and `max_context_bytes` to 65,536. Both limits include only preceding files, each encoded as `path + "\n" + source + "\n"`. Consume the context before the next successful call, reset, move or destruction.

## Slicing and chunking

```cpp
namespace fim = data_code_fim;
fim::SingleFileGenerator file({"sum.rs", "fn sum(a: i32, b: i32) -> i32 { a + b }\n"});
fim::ChunkCursor cursor(file.boundary_map(), 32);
std::string_view chunk;
while (cursor.next(chunk)) std::cout << chunk;
```

`SingleFileGenerator` borrows an immutable path and source. Keep them alive for all samples. `scan_boundaries(source, language)` also works independently. Keep its map alive for `ChunkCursor`. Construction validates and indexes the input. Both single-file `next` operations and `GenerationStats::observe` allocate no heap memory. `chunk_source(map, max_bytes)` collects chunk views in a vector.

Chunks cover every byte in order. A cut prefers a completed block at a line ending, then a whole line, a syntax endpoint, or a character boundary. A zero budget or one too narrow for any individual character throws `std::invalid_argument`. Invalid UTF-8 paths and sources are rejected. No cut splits a codepoint or CRLF pair.

Language inference recognizes C/C++, Python, Rust and TypeScript/JavaScript extensions. Unknown files use line boundaries. Lexical rules handle quoted text, raw strings, nested Rust comments, Python indentation, JavaScript templates and common regex literals. Multiline literals and block comments stay together for line selection. Function bodies exclude enclosing braces. Complex macros, nested template expressions, unusual signatures and incomplete syntax can cause misclassification. All samples preserve `prefix + middle + suffix == source` independently of the classification.

## Sampling

- `fim_rate` defaults to 1. `psm_ratio` and `spm_ratio` are relative nonnegative weights, both 0.5 by default. At least one must be positive.
- Lengths count Unicode codepoints, with CRLF counted once. `Fixed` targets `middle_len` (64). `Uniform` draws inclusively from `min_middle_len` to `max_middle_len` (1 to 256). `Geometric` starts at the minimum and stops with `geometric_probability` (0.1) per step or at the maximum. The available source length caps each draw. A shorter file than the minimum yields the whole file.
- `syntax_rate` (0.8) selects uniformly among eligible span types, then chooses the closest available length within the configured bounds. Shorter lengths win ties. Equal-length occurrences are sampled uniformly. Other draws, including cases with no eligible spans, use a uniformly placed cursor range (`mid_line`) of the drawn length. Cursor ranges can cross lines. Use `syntax_rate = 0` for exact length sampling.
- Invalid probabilities, nonfinite weights, zero lengths and reversed length bounds throw `std::invalid_argument`.

## Output

`write_jsonl` emits compact UTF-8 records with fixed field order and LF termination. `middle_begin` and `middle_end` are half-open byte offsets in the target. Context has its own field. `write_raw` places context at the front of the prefix. Each raw record ends with LF.

```text
PSM  <fim_prefix>{context}{prefix}<fim_suffix>{suffix}<fim_middle>{middle}<fim_end>
SPM  <fim_suffix>{suffix}<fim_prefix>{context}{prefix}<fim_middle>{middle}<fim_end>
```

The PSM and SPM labels above identify the layouts. Raw source bytes are unescaped. Use JSONL when source may contain sentinel text, and open files in binary mode to preserve exact line endings. Statistics include format totals, source and context bytes, and counts plus total, minimum and maximum middle bytes per span type.

## Build and verify

The commands below use the workspace build scheduler. Outside this workspace, omit `oss-build-slot`.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DFIM_SANITIZE=ON -DFIM_BUILD_BENCH=OFF
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
./build-rel/fim_gen_bench
```

The sanitizer option requires both AddressSanitizer and UndefinedBehaviorSanitizer. For multi-configuration builds, select Release with `--config Release` and `-C Release` when testing.

## Benchmark

`bench/fim_gen_bench.cpp` uses seed 1234567, 64 synthetic files equally split across the four language families, eight functions per file, two context files and uniform length targets from 8 to 128. Timings exclude indexing and 4,096 warm-up samples. The generation rate counts target bytes viewed. The JSONL rate counts serialized bytes written to a counting stream, including context. MB means 1,000,000 bytes. Latency is the mean time per sample.

One Linux x86-64 Release run with GCC 13.3 produced the following results.

| Operation | Samples | Samples/sec | MB/s | ns/sample |
| --- | ---: | ---: | ---: | ---: |
| Generate views and context | 1,000,000 | 10,726,336.45 | 10,502.42 | 93.23 |
| Generate and serialize JSONL | 100,000 | 206,084.17 | 678.93 | 4,852.39 |
