# safetensors-mxfp4-to-gguf-streaming

A standalone MIT-licensed C++20 repacker for MXFP4 and MXFP8. It preserves
the stored bits, interleaves E8M0 scales, aligns each tensor/expert slice
to 4096 bytes, and verifies the entire GGUF v3 file before publication.
The `mxpack` architecture is a byte pack with an embedded index. Inference
engines need a reader for this layout.

## Build and test

Use CMake 3.20+, a 64-bit C++20 compiler and standard library with threads.
No third-party libraries or downloads are required.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build -j1 --output-on-failure
./build/bench_st_repack 128 2 8

cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DMXPACK_SANITIZERS=ON
cmake --build build-san -j1
ctest --test-dir build-san -j1 --output-on-failure
```

The benchmark arguments are packed weight MiB, worker count and total pool
MiB. Decimal MB/s and GB/s count weights plus scales once. Timing includes
planning, I/O, packing, checkpoints and read-back, and excludes fixture setup.
The combined ASan/UBSan option uses GCC or Clang.

## Convert

```sh
tool=./build/safetensors-mxfp4-to-gguf-streaming
"$tool" --index model.safetensors.index.json -o model.gguf --threads 4 --buffer-mib 8
"$tool" --verify model.gguf

"$tool" a.safetensors b.safetensors -o hot.gguf --layer-range 3:8 \
  --experts 0,2,5 --layer-order 8,7 --expert-order 5,2 --stop-after 2
"$tool" a.safetensors b.safetensors -o hot.gguf --layer-range 3:8 \
  --experts 0,2,5 --layer-order 8,7 --expert-order 5,2 --resume
```

Use either a complete `weight_map` with relative filenames or direct shards.
Weights and scales may live in different files. Names ending in
`weight_packed` (MXFP4, U8/I8 packed bytes or logical F4) or `weight`
(MXFP8, F8_E4M3/F8_E5M2 variants or U8/I8) pair with `weight_scale`.
Each 32 values require one E8M0 byte (U8, I8, E8M0, F8_E8M0 or F8_E8M0FNU).
Scales can be flat, reduce the last dimension or correspond to an explicit
final block dimension. Ordinary unpaired dense weights are skipped.

- Layer and expert IDs come from dot-separated names such as
  `model.layers.3.mlp.experts.5.up.weight_packed`. Singular and
  `layer_3` / `expert_5` forms work too. An unnumbered `experts` or
  `expert` segment on a rank-two or higher weight means axis zero holds experts.
- Ranges are inclusive. Each filter excludes entries lacking its ID.
  Ordering lists give priority to the listed IDs. Remaining IDs are ascending,
  shared entries last. The sort keys are layer, expert, then source weight name.
- Workers read and pack into a single fixed ring of two slots per thread.
  The default is two workers and 8 MiB total (1–32 workers, 1–256 MiB by CLI).
  Verification reuses the memory budget after packing. Metadata is separate
  and bounded to stay below 2 GiB. Limits are 4096 shards, 64 MiB per header
  or index, 262144 input tensors and expanded slices each, rank 8, 512-byte
  names and 32 MiB each of source names and expanded name/type/shape text.

## Checkpoints and layout

One writer per destination. Existing outputs are refused. The writer flushes
`FILE.partial` before appending each slice ordinal and CRC32C to `FILE.journal`.
Resume with unchanged inputs, paths, selection and order. Worker and buffer
settings may change. Resume checks the plan against shard sizes, modification
times and headers, validates journal records and rereads committed slices
without repacking them. A short final record is discarded. Complete corrupt
records or payloads are rejected. Final verification precedes rename and
journal cleanup. Flushes support process interruption, without a power-loss
durability guarantee. Keep sources immutable throughout conversion and resume.

GGUF tensor `mx.N` is a one-dimensional I8 byte view. Each block is one scale
byte followed by 16 (MXFP4) or 32 (MXFP8) weight bytes in source order.
Zero padding rounds each slice up to a 4096-byte boundary and is excluded
from the tensor length. Parallel metadata arrays under `mxpack.` carry
`weights`, `dtypes`, original `shapes` (x-separated), `layers`, `experts`,
`widths` and payload `crc32c` by ordinal. Missing IDs use UINT32_MAX.
`mxpack.header_crc32c` covers the padded header with that field zeroed.
`--verify` checks this schema, lengths, offsets, padding and all checksums.
