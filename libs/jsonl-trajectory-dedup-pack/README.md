# jsonl-trajectory-dedup-pack

A single-threaded, dependency-free C++20 library and CLI for cleaning coding trajectories and packing one indexed, 64-byte-aligned training shard per run. MIT licensed.

## Build and check

Use CMake 3.16+ and a compiler with C++20 standard library support.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build --output-on-failure -j1
./build/bench_traj_pack 64 24

cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DTRAJ_SANITIZE=ON -DTRAJ_PORTABLE_CRC=ON
cmake --build build-san -j1
ctest --test-dir build-san --output-on-failure -j1
```

The sanitizer option enables ASan and UBSan with GCC or Clang. Portable CRC32C can be forced to test the fallback for CPUs without SSE4.2.

## Pack and read

Supply one UTF-8 JSON object per line. For example, save the following line in `input.jsonl`.

```json
{"messages":[{"role":"user","content":"Run the checks"},{"role":"tool_call","id":"check","content":"run tests"},{"role":"tool_result","tool_call_id":"check","content":"All passed"},{"role":"assistant","content":"All tests passed."}]}
```

```sh
./build/traj_pack pack input.jsonl train.tpk --prefix 'private:' --pattern 'ref-[A-Z][0-9]+'
./build/traj_pack verify train.tpk
./build/traj_pack unpack train.tpk 0
./build/traj_pack unpack train.tpk > cleaned.jsonl
```

Use `-` as the input for stdin. The CLI requires a new output path. It skips rejected lines, prints counters to stderr and exits nonzero on I/O, argument or verification errors. Record numbers start at zero.

- `messages` or `turns` contains objects with the four roles shown above and string `content`. Sessions start with a user and end with an assistant. Each tool call requires an immediate result, with matching string IDs if supplied (`id`, `call_id` or `tool_call_id`). Parallel tool calls are unsupported.
- Malformed JSON, invalid UTF-8, blank turns, dangling calls, explicit errors, unsuccessful status flags, nonzero exit codes and truncation markers are rejected. The parser validates skipped metadata and borrows unescaped strings. Only cleaned roles and content enter the shard.
- Defaults are `--line-bytes 8388608`, `--max-turns 4096`, `--min-turns 2` and `--min-bytes 8` across trimmed, decoded turns. Oversized lines are discarded through the next newline. Tool results are capped after redaction at `--tool-bytes 65536` on a UTF-8 boundary.

## Redaction and deduplication

Rules run left to right on decoded content. The first match wins and its replacement is never rescanned. Built-in prefixes include `/home/`, `/Users/`, `C:\Users\`, `sk-`, `Bearer `, `token=` and `api_key=`. Use `--no-defaults` to disable them. Repeat these options to add rules replacing matches with `[REDACTED]`.

| Option | Match |
| --- | --- |
| `--literal TEXT` | Exact case-sensitive substring |
| `--prefix TEXT` | Prefix plus following bytes until ASCII whitespace, control, quote, comma, semicolon or closing bracket |
| `--pattern EXPR` | ASCII literals, `?` for one ASCII byte, classes like `[a-z0-9]`, backslash escaping and a final `+` to repeat the last atom one or more times |

The C++ `traj::Redactor` also accepts custom replacements. Review rules against your data, since unrecognized sensitive formats can pass through.

The last `--window 16384` accepted records are retained as fingerprints (maximum 1,048,575, zero disables filtering). Exact matches use a 64-bit noncryptographic content hash. Role-specific whitespace tokens are split into at most 32-byte features. Adjacent pairs vote for 64 SimHash bits. One-permutation MinHash uses 64 minima and excludes jointly empty bins when estimating Jaccard similarity.

Four SimHash bands and sixteen MinHash bands probe at most four slots each. A candidate is rejected for Hamming distance `<= 2` or estimated Jaccard `>= 0.85` by default. Tune `--hamming` and `--jaccard` for your corpus. Similar boilerplate can cause false positives. Sampling, bucket eviction and the finite window can miss duplicates.

## Shard layout

All integers are little-endian. The 64-byte header contains `TRAJPK01`, the index offset and count (u64 each), index CRC32C (u32), 32 reserved bytes and a CRC32C of the first 60 bytes. Each aligned payload concatenates turns as a role byte (0 through 3 in user, assistant, tool_call, tool_result order), u32 byte length and UTF-8 content. Zero padding aligns the next payload, index and file end.

Each 32-byte index entry stores u64 offset, length excluding padding and content hash, then u32 turn count and payload CRC32C. The writer spools entries to a temporary file, using 32 bytes of scratch disk per accepted record. RAM scales with the largest permitted line, rule expansion and fingerprint window. `traj::ShardReader` validates the index in bounded blocks on open. `read(i)` seeks directly to a record, checks its integrity and returns views valid until the next read.

## Benchmark

`bench_traj_pack [MiB] [cases-per-session]` generates synthetic five-turn coding sessions with test logs, escaped code and a path to scrub. Timing includes file input, cleaning, deduplication, shard output and index finalization. Generation and full readback verification are outside the timer. MB/s uses decimal input bytes and buffered file I/O.

With GCC 13.3 `-O3` on a Ryzen 7 5800X, `taskset -c 0 ./build/bench_traj_pack 64 24` reached **337.8 MB/s** median over three runs, retaining all 14,925 records. A 256 MiB run reached 332.7 MB/s with 14,208 KiB peak RSS. Shorter or more repetitive inputs change both throughput and match rates.
