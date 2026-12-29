# hobbit-mixed-gguf-repacker

`hobbit-mixed-gguf-repacker` is a standalone C++20 utility for choosing high-precision
expert slices for hot experts and low-precision slices for cold experts in two
same-topology GGUF v3 files. It uses only the C++ standard library and is released
under the MIT license in `LICENSE`.

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build -j1
ctest --test-dir build --output-on-failure
build/bench_mixed_repacker
```

The project enables `-Wall -Wextra -Wpedantic` with GCC and Clang, and `/W4` with
MSVC. Sanitizer validation can be run with a separate build directory.

```sh
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer'
cmake --build build-asan -j1
ctest --test-dir build-asan --output-on-failure
```

## Command line

```text
hobbit-mixed-gguf-repacker --core CORE.gguf --tier TIER.gguf \
  --plan PLAN.txt --mode manifest|hybrid --output OUTPUT [--dry-run] \
  [--buffer-bytes N]
```

A plan has one row per layer. The fields are `layer K_hi K_lo` followed by the
hot expert IDs. `K_hi` equals the number of IDs and `K_hi + K_lo` equals the
expert count. Rows can appear in any order, and IDs must be unique and in range.

```text
# layer K_hi K_lo hot-expert-ids
0 2 2 0 3
1 1 3 2
```

`--dry-run` validates both GGUF files and the plan, then prints the exact hybrid
pack size, manifest size, raw high/low footprints, source aligned-read estimate,
padding, and read-amplification ratio without creating an output file.

## Input contract

The parser accepts GGUF version 3 little-endian files. Topology comes from
`hobbit.num_layers`, `hobbit.num_experts`, `hobbit.hidden_dim`, and
`hobbit.inter_dim`. Standard `llama.block_count`, `llama.expert_count`,
`llama.embedding_length`, and `llama.feed_forward_length` aliases are accepted.
Expert tensors use names such as
`blk.0.expert.3.gate.weight`, `up`, and `down`. Packed expert tensors such as
`blk.0.ffn_gate_exps.weight` are also accepted when their byte span divides
exactly by the expert count.

A source may carry a 16-byte `HOBCRC32` footer containing a CRC32C of the GGUF
data region. The footer is checked during open, planning, and output generation.
Files without the optional footer remain usable and receive CRC checks for every
output slice.

## Output formats

`manifest` writes a compact binary virtual manifest. It has a 64-byte CRC32C
header and 64-byte records containing layer, expert, projection, source file ID,
GGML type, aligned source offset and length, sub-offset, raw length, and a
per-slice CRC32C. It contains no tensor payload and is suitable for zero-copy
serving with the two source files.

`hybrid` writes a single sector-aligned `HOBHPK01` pack. A 4 KiB header is
followed by fixed records and a 4 KiB-aligned data area. For each layer, hot core
experts are written before cold tier experts. Each expert starts on a 4 KiB
boundary, while its gate/up/down payloads remain contiguous. The header stores a
global CRC32C and each record stores a per-slice CRC32C. The writer performs a
full bounded read-back verification before returning.

All source copying and verification uses the caller-selected buffer, defaulting
to 4 MiB and capped at 64 MiB. No allocation scales with tensor payload size.
