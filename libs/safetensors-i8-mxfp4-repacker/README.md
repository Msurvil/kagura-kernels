# safetensors-i8-mxfp4-repacker

A standalone C++20 library and CLI for lossless conversion of split MXFP4 tensors into 17-byte blocks. MIT licensed. No external library dependencies.

## Build and run

Use CMake 3.20 or newer with GCC, Clang, or MSVC 19.44. The commands use this workspace's build scheduler. Omit the `oss-build-slot` prefix on machines without it.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1 --config Release
oss-build-slot ctest --test-dir build-rel -j1 -C Release --output-on-failure

./build-rel/safetensors-i8-mxfp4-repacker --manifest --align64 --verify model.safetensors model.mx
./build-rel/safetensors-i8-mxfp4-repacker --manifest --align64 --verify-only model.safetensors model.mx
./build-rel/repack_bench
```

Multi-configuration generators place the executables under `build-rel/Release/`. The CLI requires a new output path when converting. Use the same manifest and alignment flags when verifying an existing file. Pass `--scalar` to bypass runtime AVX2 selection or configure with `-DMXFP4_AVX2=OFF` to omit those kernels entirely.

## Input contract

For logical shape `[..., K]`, K must be positive and divisible by 32. All leading dimensions must match. Each combination of leading indices forms one row. Vectors have one row.

| Tensor | dtype | Stored shape | Encoding |
| --- | --- | --- | --- |
| `*.weight` | I8 | `[..., K]` | One E2M1 code in 0–15 per byte. Other values fail conversion. |
| `*.weight` | U8 | `[..., K/2]` | Even index in the low nibble, odd index in the high nibble. |
| `*.weight_scale` | U8 | `[..., K/32]` | One E8M0 byte per group of 32 weights. |

Choose one weight layout per pair. All matching suffixes require partners. Unrelated tensors are validated and omitted. The parser supports BOOL, I8/16/32/64, U8/16/32/64, F16/32/64, BF16, C64, F8_E4M3, F8_E5M2 and F8_E8M0. It checks the 8-byte little-endian length, UTF-8, JSON fields and duplicate keys, string metadata, shape arithmetic, and complete, nonoverlapping coverage of the payload. Only spaces may follow the root object. Default `HeaderLimits` allow 100,000,000 header bytes, one million tensors and as many metadata keys, and rank 64.

## Output format

Pairs are ordered by decoded UTF-8 weight name, then by row in storage order. Each block starts with the original scale byte followed by 16 low-nibble-first bytes. Raw output concatenates blocks with no framing. `--align64` adds zero bytes after each row, including the last, to round its stride up to 64 bytes.

`--manifest` prefixes the data with an unsigned 8-byte little-endian length and that many bytes of UTF-8 JSON. With alignment enabled the length includes trailing spaces that bring the first row to a 64-byte boundary. Example for two rows of 64 weights without alignment follows.

```json
{"format":"MXFP4","version":1,"row_alignment":1,"tensors":[{"name":"a.weight","source_dtype":"I8","shape":[2,64],"offset":0,"row_stride":34}]}
```

Shapes count logical weights. Offsets are relative to the first byte after the manifest. Strides and offsets are in bytes. To invert a block, read its scale, then use the packed bytes directly for U8 or call `Codec::unpack` for I8 codes.

E2M1 bit 3 carries the sign, including negative zero. Bits 0–2 select from `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`. A scale byte s below 255 multiplies by 2^(s−127). `dequantize_bits` produces binary32 bits with exact subnormals, signed infinity on overflow, and a canonical quiet NaN for s = 255. Verification checks the manifest, padding, length, scale, each decoded code and its binary32 bits, so NaNs and overflow cannot hide corruption.

## Library use

Link the CMake target `mxfp4` and include `<mxfp4/repacker.hpp>`.

```cpp
mxfp4::FileReader source("model.safetensors");
mxfp4::Mxfp4Repacker plan(source, {.align_rows = true, .manifest = true});
mxfp4::FileWriter output("model.mx");
plan.repack(output);
output.close();
mxfp4::FileReader saved("model.mx");
plan.verify(saved);
```

Keep the seekable source alive and unchanged. Construction allocates for the header, tensor plan and optional manifest. Each subsequent pass uses 50 KiB of fixed batch storage for up to 1,024 blocks, independent of tensor size. `MemoryReader` and `MemoryWriter` use caller-owned, disjoint buffers. Size the destination with `plan.output_size()`. Successful in-memory passes allocate no heap memory. Errors throw standard exceptions. Discard partial output after a failed write or invalid code.

## Verification and benchmark

```sh
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DMXFP4_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

The sanitizer option uses ASan and UBSan with GCC or Clang. Eight CTests cover all 4,096 code/scale combinations, strict parsing, malformed inputs, layout inversion, corruption, streaming boundaries, allocation counts, file I/O and the CLI.

Measured on Linux x86-64, Ryzen 7 5800X, GCC 13.3 Release, one thread. Each case uses 11,796,480 weights and produces 6,266,880 bytes. Repack latency is the median of 11 in-memory runs after one warm-up, with tight rows and no manifest. Decimal GB/s counts either source weights plus scales or output bytes. Generation, parsing and storage I/O are excluded. A separate verification pass reported bit-exact parity for every case.

| Rows × K | Input and path | Repack ms | Input GB/s | Output GB/s | Verify ms |
| --- | --- | ---: | ---: | ---: | ---: |
| 5120 × 2304 | I8 scalar | 3.448 | 3.528 | 1.818 | 52.434 |
| 5120 × 2304 | I8 AVX2 | 3.090 | 3.937 | 2.028 | 52.135 |
| 5120 × 2304 | U8 copy | 0.550 | 11.402 | 11.402 | 56.845 |
| 2304 × 5120 | I8 scalar | 3.334 | 3.649 | 1.880 | 52.402 |
| 2304 × 5120 | I8 AVX2 | 3.072 | 3.960 | 2.040 | 52.041 |
| 2304 × 5120 | U8 copy | 0.557 | 11.251 | 11.251 | 56.840 |
