# quant-kv-scale-calibrator

A standalone C++20 library for offline and streaming KV-cache calibration, packed K8V4 and FP8 E4M3 codecs, and dense attention verification. MIT licensed. Only the standard library is required.

## Build and test

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/kv_calib_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Debug -DKVCAL_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

`oss-build-slot` is a workspace job limiter. Omit the prefix outside this environment. For multi-configuration builds, select Release with `--config Release` and test with `-C Release`. Sanitizers require GCC or Clang. To embed the library, use `add_subdirectory` and link `kvcal::kvcal`.

## Calibrate one layer

K and V are finite, contiguous float arrays in `[T,H,D]` order. Each head has `G = ceil(D/group_size)` independent groups, including any short final group. Group sizes 1 and D give per-channel and per-head calibration. Each layer and tensor uses its own spec and scales.

```cpp
#include <kvcal/attention.hpp>
#include <kvcal/calibration.hpp>
#include <kvcal/serialization.hpp>

kvcal::Distortion evaluate(std::span<const float> q, std::span<const float> k,
                           std::span<const float> v) {
    using namespace kvcal;
    const AttentionShape shape{8, 8, 128}; // KV heads, query heads, D
    const Spec ks{0, 8, 128, 1, Format::i8_symmetric};
    const Spec vs{0, 8, 128, 32, Format::u4_asymmetric};
    const auto tokens = k.size() / ks.elements_per_token();
    const auto w = attention_weights(shape, q, k);
    const auto table = calibrate(ks, k, Method::mse, w);
    std::vector<Scale> v_scales(tokens * vs.scales_per_token());
    calibrate_tokens(vs, v, v_scales);

    std::vector<std::uint8_t> kb(tokens * ks.bytes_per_token()), vb(tokens * vs.bytes_per_token());
    std::vector<float> kh(k.size()), vh(v.size());
    quantize(ks, k, table.scales, kb);
    quantize(vs, v, v_scales, vb);
    dequantize(ks, kb, table.scales, kh);
    dequantize(vs, vb, v_scales, vh);
    return verify_attention(shape, q, k, v, kh, vh);
}
```

Use `Format::e4m3` for either or both tensors. The codecs accept shared `[H,G]` or dynamic `[T,H,G]` scales. Successful calls allocate no heap memory. Supply disjoint, exactly sized buffers. Invalid dimensions, nonfinite inputs to calibration or quantization, and invalid scales raise exceptions.

| Format | Stored codes and scale |
| --- | --- |
| `i8_symmetric` | Signed −127…127, peak / 127 |
| `i8_asymmetric` | Signed −128…127, range / 255 |
| `u4_symmetric` | Codes 1…15, zero point 8, peak / 7 |
| `u4_asymmetric` | Codes 0…15, range / 15 |
| `e4m3` | Bias 7, peak / 448, subnormals down to 2⁻⁹, NaNs at 0x7f and 0xff |

Affine ranges include zero. The zero point is the lowest code plus the rounded distance from the lower bound to zero in steps. Integer encoding rounds the scaled value halfway away from zero, adds the zero point and saturates. FP8 rounds ties to even and saturates at ±448. All-zero groups use step 1. Four-bit rows start at a byte boundary with the even channel in the low nibble and any unused high nibble zero.

## Calibration and persistence

- `calibrate` reduces across tokens. `calibrate_tokens` produces separate scales for each token. Pass optional `Statistics` matching the scale count for extrema, sample count, both absolute percentiles and the selected MSE alpha. Per-token percentiles or statistics require caller scratch of at least `group_size` floats.
- `Method::absmax` uses the full range. `p999` and `p9999` clip at the exact nearest rank of absolute samples, falling back to the full range for a zero threshold. With 4,096 samples per channel, 99.99% selects the maximum.
- `Method::mse` minimizes weighted squared reconstruction error per group using the actual codec on 31 range multipliers from 1.00 to 0.70. Ties favor less clipping. Weights may be uniform (default), per token and head, or per element. `attention_weights` returns mean token probabilities across queries sharing a KV head. This objective approximates attention impact and does not guarantee lower output error on every input.
- `OnlineCalibrator::update` consumes whole-token chunks. `snapshot` uses exact extrema and two bounded P² sketches per group. Estimates depend on sample order. While the nearest rank is the maximum, it returns that maximum. For exact grid MSE call `begin_mse()`, replay the same samples in order via `score(chunk, weights)`, then call `snapshot(Method::mse)`. Chunk sizes can change. Replay length is checked. Use `reset()` to start a fresh stream.
- `serialize(table)` and `deserialize(bytes)` exchange one static table. KVS1 contains four magic bytes, a format byte (1–5 in table order), three zero bytes, then little-endian uint32 layer, H, D and group size. Each head-major group stores a binary32 step and, only for affine formats, one zero-point byte. Signed fields use two’s complement. A little-endian CRC32C over all preceding bytes closes the record.

## Measured benchmark

One single-threaded Linux Release run on a Ryzen 7 5800X with GCC 13.3 calibrated **40 layers × 4,096 tokens × 8 heads × 128 channels** for both K and V. K used per-channel symmetric INT8 and V used per-token asymmetric U4 in groups of 32. Full-range calibration took **0.374 s**, averaging **9.351 ms/layer**, **897.074 million elements/s** or **3.588 GB/s** of float inputs. Aggregate attention SQNR was **13.352 dB**. Timing covers scale fitting only. Data generation, codec round trips, attention and the extra comparisons are excluded.

The fixed-seed workload uses uniform K and V in [−1,1), four positive queries per head and one negative spike of magnitude 64–112 per key channel. Eight channels spike together on low-attention rows. The following comparison uses layer 0 only and can be repeated with `--quick`.

| Method | Max output error | Output KL | Attention KL | SQNR (dB) |
| --- | ---: | ---: | ---: | ---: |
| K8V4 absmax | 0.007586 | 2.517e−6 | 0.020358 | 13.23 |
| K8V4 99.9% | 0.002888 | 2.691e−7 | 0.001875 | 22.97 |
| K8V4 weighted MSE | 0.006726 | 1.501e−6 | 0.011153 | 15.51 |
| FP8 KV absmax | 0.001090 | 4.995e−8 | 0.000129 | 30.29 |

On this synthetic layer, weighted MSE reduced maximum output error by **11.3%** and percentile clipping by **61.9%** against K8V4 absmax. Percentile clipping can discard the full spike, while the MSE grid retains at least 70% of the peak.

Verification computes unmasked `P = softmax(Q Kᵀ / √D)` and `Y = P V` in double precision. Consecutive query heads share a KV head when Hq is a multiple of H. Maximum error, RMSE and SQNR use raw Y, with SQNR equal to 10 log₁₀(total signal energy / total error energy). Both KLs average reference-to-reconstruction divergence in nats over query rows. Attention KL uses P. Output KL applies a channel-wise softmax to signed Y first.
