# quant-kquant-block-encoder

`quant-kquant-block-encoder` is a standalone C++20 library for encoding and auditing three hierarchical quantized tensor formats. It has no runtime dependencies and keeps all encode and decode storage supplied by the caller.

## Formats

| Format | Weights per unit | Stored bytes per unit | Bits per weight |
| --- | ---: | ---: | ---: |
| `Q8_0` | 32 | 34 | 8.5 |
| `SB4` | 256 | 148 | 4.625 |
| `SB6` | 256 | 210 | 6.5625 |

`Q8_0` stores an FP16 scale followed by 32 signed eight-bit values.

`SB4` stores eight 32-weight asymmetric sub-blocks. Each super-block contains FP16 scale and minimum references, eight quantized sub-block scales, eight quantized sub-block minima, and 128 packed nibbles.

`SB6` stores sixteen 16-weight symmetric sub-blocks. Each super-block contains an FP16 reference scale, sixteen eight-bit sub-block scales, and 256 packed six-bit signed values.

All multi-byte fields use little-endian order. Inputs whose length is not an exact format multiple are rejected.

## API

The public header is `include/kquant/kquant.hpp`.

```cpp
std::vector<float> values(256);
std::vector<std::byte> packed(kquant::encoded_size(kquant::Format::sb4, values.size()));
std::vector<float> reconstructed(values.size());

kquant::EncodeOptions options;
options.mse_refine = true;
options.importance = importance;
options.path = kquant::Path::automatic;

kquant::encode(kquant::Format::sb4, values, packed, options);
kquant::decode(kquant::Format::sb4, packed, reconstructed);
```

`encode_scalar` and `decode_scalar` are deterministic reference paths. `encode_avx2` and `decode_avx2` select AVX2 kernels when the processor supports them and retain scalar behavior when AVX2 is unavailable. The fast paths use vector reductions and vector reconstruction for packed formats. The scalar reference uses FP32 quantization arithmetic and the auditor accumulates metrics in FP64.

`mse_refine` performs a small weighted least-squares refinement for each sub-block. Supplying an empty importance span gives every weight unit importance. Non-positive or non-finite importance values contribute zero.

`audit` reports bits per weight, SQNR in dB, RMSE, maximum absolute error, and cosine similarity. `audit_all` evaluates all three formats using caller-provided scratch and packed buffers.

## Build and test

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure
```

The test suite has eight focused CTests covering round trips, packed formats, scalar and AVX2 parity, edge values, weighted refinement, SQNR ordering, allocation-free hot paths, and input boundaries.

The sanitizer build uses the same source with address and undefined behavior checks.

```sh
oss-build-slot cmake -S . -B build-asan \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer'
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure
```

## Benchmark

The reproducible benchmark encodes a 5120 by 2304 matrix three times per path. The following Release run was measured in this repository.

| Format | Scalar GB/s | AVX2 GB/s | Scalar Mweights/s | AVX2 Mweights/s | SQNR dB | RMSE | Max error | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | 0.383 | 0.423 | 360.722 | 398.044 | 45.433 | 0.005 | 0.020 | 1.000 |
| SB4 | 0.171 | 0.201 | 296.064 | 347.287 | 22.150 | 0.078 | 0.269 | 0.997 |
| SB6 | 0.202 | 0.213 | 246.111 | 259.191 | 34.285 | 0.019 | 0.082 | 1.000 |

Run it with `build-rel/kquant_enc_bench` after the Release build. The reported ordering for this matrix is `SQNR(Q8_0) > SQNR(SB6) > SQNR(SB4)`.

## License

The project is distributed under the existing MIT `LICENSE` file.
