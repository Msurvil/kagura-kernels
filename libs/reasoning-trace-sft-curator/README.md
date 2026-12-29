# reasoning-trace-sft-curator

A single-threaded C++20 library and CLI for screening, deduplicating, splitting and
packing JSONL reasoning sessions. MIT licensed, with no external libraries.

## Build and run

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/reasoning-trace-sft-curator data.jsonl out --context-len 8192 --val-fraction 0.1 --seed 42
./build-release/bench_trace_curator
```

CMake 3.20+ and a C++20 compiler are required. With Visual Studio, build with
`--config Release`, test with `-C Release` and run executables under `Release/`.
Use `-` for standard input. Existing result files cause an error. Library users
can link the CMake target `trace_curator`, include
[`trace_curator/curator.hpp`](include/trace_curator/curator.hpp) and call
`trace_curator::curate(input_stream, output_path, config)`.

## Input

Supply one UTF-8 object per line. For example, a session with a measured token count
could look like this.

```json
{"repo":"org/lib","topic":"io","tokens":82,"turns":[{"role":"user","content":"Check the parser."},{"role":"assistant","reasoning":"I will compare the byte offsets before and after an escaped quote, then run the regression test."},{"type":"tool_call","name":"test"},{"type":"tool_result","success":true,"content":"passed"},{"role":"assistant","content":"The parser preserves the offset."}]}
```

- Use `turns`, `messages` or `steps`. The parser accepts `role` or `type`, string
  `content` or `text`, typed content blocks, `reasoning` or `thinking` steps,
  assistant `reasoning_content`, inline `<think>` or `<thinking>` blocks and
  `tool_calls`. A flat object with optional `prompt`, `reasoning` and `assistant`
  also works. JSON nesting is limited to 64 levels.
- Set `repo` or `repository` and `topic` directly or inside `tags`. Use consistent,
  case-sensitive identifiers. Unknown metadata stays in the original session.
- Supply positive integer `tokens` or `token_count` **including template and separator
  costs** for a model-specific cap. Otherwise the estimate is one token per four
  decoded text bytes, rounded up, plus four per step. The CLI reports how many
  sessions used estimates. Packing enforces the supplied or estimated budget.

## Screening and outputs

Each session envelope contains the original `session`, `tokens`, `quality_score`
in [0, 1], `degraded` and `degraded_reasons`. Every triggered rule contributes its
tag. The score starts at one and deducts 0.2 per reason and 0.1 times each of
the stub and repetition ratios, floored at zero.

| Reason | Default trigger |
| --- | --- |
| `empty_or_missing_reasoning` | No nonblank reasoning |
| `too_short_or_truncated` | Fewer than `--min-turns 2` nonempty steps or `--min-chars 80` generated Unicode characters, unfinished final answer or fence, or explicit truncation |
| `high_stub_ratio` | More than `--max-stub-ratio 0.40` of nonblank fenced code lines contain TODO, FIXME, NOT_IMPLEMENTED or a stub such as an empty function body |
| `repetitive_ngram_loop` | Repeated five-grams exceed `--max-repeat-ratio 0.60` in a generated step or across generated text, with at least eight five-grams |
| `unrecovered_tool_error_streak` | At least `--error-streak 2` consecutive failed tool outcomes without a later success |

Steps include separate reasoning and answer blocks. Tool outcomes use `success`,
`ok`, `failed`, `is_error`, `error`, `status`, `exit_code` or a leading error marker
in result text. Screening is heuristic. Flagged sessions always go to
`quarantine.jsonl` before deduplication. Clean over-budget sessions go to
`oversize.jsonl`. Invalid records go to `malformed.jsonl` with a one-based line
number and `raw_bytes` encoded as one Unicode code point per byte.

Each line of `train.jsonl` or `val.jsonl` is a pack with `group`, `topic`,
`context_len`, total `tokens` and a `sessions` array of clean envelopes in sequence
order. Downstream trainers apply their own template, tokenization and attention masks.

## Algorithms and limits

- Global exact dedup uses `--hash xxh3` (64-bit) or `--hash sha256` (FIPS 180-4)
  on length-framed decoded steps with roles and outcomes. IDs and tags are excluded.
  Digest equality counts as exact. Prefer SHA-256 for lower collision risk.
- Densified one-permutation MinHash uses 64 minima over whitespace-delimited
  five-grams, splitting long words every 16 bytes. Sixteen four-value bands each
  probe up to eight recent representatives via expected O(1) hash lookups.
  Matching at least `--similarity 0.80` of the signature drops a candidate.
  This approximate filter can miss neighbors in crowded buckets. First occurrence wins.
- A repository stays in one split across all topics. Missing repositories group
  by topic, then fall back to a single untagged group. The split targets a fraction
  of **groups**. Each votes in its most frequent topic. Seeded hashes order strata
  and groups, with cumulative rounding and both splits populated when possible.
- Stable first-fit decreasing uses a max tree for O(n log n) time within each
  group and topic. Utilization depends on the length distribution and group sizes.
  Input is read once. Temporary disk holds accepted envelopes, while memory holds
  the current line, reusable analysis buffers, dedup indexes and packing metadata.

## Verification

```sh
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DCURATOR_SANITIZERS=ON
cmake --build build-sanitize -j1
ctest --test-dir build-sanitize -j1 --output-on-failure
taskset -c 1 ./build-release/bench_trace_curator 16000
taskset -c 1 ./build-release/bench_trace_curator 16000 long
```

Use GCC or Clang for ASan and UBSan. Linux `taskset` is optional. The benchmark
generates a deterministic mixed corpus before timing, checks routing counts and
reports decimal input MB/s including parsing, screening, both dedup stages, disk
spooling, splitting, packing and file output through close. The filesystem cache
may be warm. The optional `long` workload omits the short clean traces.

On one Ryzen 7 5800X core with GCC 13.3 Release, three 16,000-line mixed runs
had a median throughput of 183.22 MB/s and 95.73% packing utilization. A long-only
run reached 220.86 MB/s and 94.91% utilization. Each run quarantined 2,000 sessions,
removed 400 exact and 400 near duplicates, and packed 13,200 clean sessions.
