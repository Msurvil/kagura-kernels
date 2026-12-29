# sm86-mxfp4-iq2xxs-dual-moe-cta

This repository provides a standalone MIT-licensed C++20 library with an
optional CUDA `sm_86` implementation for one-launch mixed-format MoE expert
GEMV. A batch has `M = 1..8`, hidden width `H = 5120`, and intermediate width
`I = 2304` by default. Every output block reads the slot ID inside the kernel.
Slots below `N_core` decode OCP MXFP4, while the remaining slots decode the
66-byte IQ2_XXS super-block. The CPU oracle uses the same byte layouts.

## Quantized layouts

MXFP4 stores 32 E2M1 values in 16 nibbles followed by one E8M0 scale byte,
for 17 bytes per block. The E2M1 codebook is `0, 0.5, 1, 1.5, 2, 3, 4, 6`
with a sign bit. IQ2_XXS stores one little-endian FP16 scale and 32
little-endian 16-bit words, for 66 bytes per 256-weight block. Each group of
32 weights contains four 8-value grid indices, four 7-bit sign indices, and a
shared 4-bit subscale. The embedded 256-entry grid uses the standard `0x08`,
`0x19`, and `0x2b` magnitudes. These layouts are self-contained and are shared
by the encoder, CPU decoder, and CUDA decoder.

The IQ2_XXS block-size convention follows the public MIT-licensed
llama.cpp/GGML format. See `NOTICE` for provenance. No third-party source or
library is required to build this project.

## Build and test

The CPU reference is always built. When `nvcc` is available, CMake enables
CUDA, sets `CMAKE_CUDA_ARCHITECTURES=86`, and passes `--ptxas-options=-v`.

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=ON
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure
build-rel/sm86_moe_bench 2 2
```

The CUDA entry point takes preallocated device buffers and descriptors. It
performs no allocations and issues one kernel launch. The launch checks
`cudaFuncGetAttributes` and returns an error if `localSizeBytes` is nonzero.
CUDA graphs can capture the call because it uses only a regular kernel launch
on the supplied stream.

## Measured benchmark

The CPU number below was measured with the checked-in benchmark on Linux with
GCC 13.3, Release flags, `M=2`, `H=5120`, `I=2304`, and two iterations. It is
an effective quantized-weight bandwidth figure, not a claim about physical
HBM bandwidth.

| path | M | H | I | effective weight GB/s |
| --- | ---: | ---: | ---: | ---: |
| CPU oracle | 2 | 5120 | 2304 | 0.094 |
| CUDA `sm_86` | 2 | 5120 | 2304 |  run `sm86_moe_bench` on a CUDA build |

## License

MIT. See `LICENSE`.
