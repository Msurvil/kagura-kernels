# vnni-direct-xmm-lut-bench

A standalone C++20 library and benchmark for ternary GEMV with unsigned Q8 inputs. The two SIMD paths share the same unpacking, dot products and reductions. They differ in how they assemble 32 weights from four 8-byte table entries.

- **GPR** loads four 64-bit integers, moves them to XMM registers, pairs them and inserts the high half into a YMM register. GCC and Clang register constraints prevent the loads from folding into vector instructions.
- **Direct-XMM** uses `_mm_loadl_epi64` and `_mm_loadh_pd` on table memory, then `_mm256_set_m128i`. No floating-point arithmetic is applied to the table bits.
- **Scalar** decodes one key at a time and accumulates signed products in INT32.

## Build and verify

Use CMake 3.20 or later and a C++20 compiler with AVX-VNNI intrinsics on x86-64. The library has no external dependencies. The commands below use this workspace's build scheduler. Outside the workspace, omit the `oss-build-slot` prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/direct_xmm_bench --threads 4 --repeats 5 --dot avx2

oss-build-slot cmake -S . -B build-asan -DXMM_LUT_SANITIZE=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_FLAGS_RELWITHDEBINFO="-O1 -g"
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For MSVC 19.44 use an x64 generator, add `--config Release` to the build and `-C Release` to CTest. The combined sanitizer option uses GCC or Clang. Use `-DXMM_LUT_SIMD=OFF -DXMM_LUT_BENCH=OFF` for a scalar-only library.

## Layout and API

Each `PackedBlock<N>` stores 32 consecutive keys, least significant bit first. The 256-entry format uses 32 bytes and the 2048-entry format uses 44. Both 64-byte-aligned tables map a key to eight signed bytes. The four low-to-high 2-bit fields select pairs from `(0,0) (+1,+1) (-1,-1) (+1,-1)`. Bits 8 through 10 independently switch the first three fields to `(+1,0) (-1,0) (0,+1) (0,-1)`. Reverse the lanes of odd-numbered pairs, counting from zero.

Link the `xmm_lut` target and include `<xmm_lut/gemv.hpp>`. This example uses one row, one block and two tokens.

```cpp
xmm_lut::Keys keys{};
keys.fill(0x55); // All +1
xmm_lut::PackedBlock<256> w[1]{};
xmm_lut::pack(keys, w[0]);
xmm_lut::Q8 x[2]{};
x[0].values.fill(2);
x[1].values.fill(3);
xmm_lut::Result y[2]{};
auto status = xmm_lut::gemv<256>({1, 1, 2}, w, x, y);
// On success y[0].sum is 512 and y[1].sum is 768.
```

For shape `{rows, blocks, M}`, supply exact contiguous spans `W[rows][blocks]`, `X[M][blocks]` and `Y[rows][M]`. Keep output separate from both inputs. Each Q8 block holds 256 unsigned bytes. Each result holds the integer dot product and `float(sum) * options.scale`. The default scale is 1. The API accepts 1–8 tokens and 1–32,896 blocks per row, keeping even the worst-case sum in INT32. Invalid keys leave the packing destination unchanged. Shape, size and dispatch errors leave output unchanged.

`Options` defaults to `Backend::direct_xmm` and `Dot::automatic`. CPUID and XCR0 gate SIMD execution. Automatic mode prefers VEX `vpdpbusd`, then AVX2 `vpmaddubsw` plus `vpmaddwd`, then scalar. Each AVX2 pair is within ±510, so saturation cannot change the sum. Explicit `Dot::avx2` and `Dot::avx_vnni` return `Status::unsupported` when unavailable or combined with `Backend::scalar`.

Nine tests cover table construction, packing, known sums, every key at every lane position, deterministic parity, accumulator limits, dispatch, span bounds and allocation counts. Release and ASan/UBSan runs gave exact INT32 and FP32 agreement, `max_abs_err=0` and zero C++ heap allocations during GEMV.

## Cold-weight benchmark

Each pass streams 128 distinct matrices of I = 2304 rows by H = 5120 weights, sharing the same M input vectors. Packed weights occupy 180 MiB or 247.5 MiB. Workers flush their weight ranges with CLFLUSH when available and synchronize before timing. Thread creation, flushing and verification are excluded. Each M has one warm-up pair followed by alternating execution order. Both paths are checked bit for bit over the full output after each pair, with a scalar check on the first row.

**GB/s** counts packed weight bytes once per pass, excluding activations, outputs and table traffic. It measures effective read throughput. **ns/block** is elapsed wall time divided by 5,898,240 packed blocks, each reused across M tokens. **Speedup** divides median GPR time by median Direct-XMM time. The benchmark accepts `--dot auto|avx2|avx-vnni` and refuses unsupported instructions.

### Measured results

Linux x86-64 VM, Ryzen 7 5800X, four visible CPUs, GCC 13.3 Release, four threads, AVX2, CLFLUSH, five timed passes per path. This host exposed AVX2 only. GCC and Clang Release disassembly confirmed the two load sequences and VEX encoding of the unexecuted AVX-VNNI path.

| Entries | M | GPR GB/s | GPR ns/block | XMM GB/s | XMM ns/block | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 1 | 4.686 | 6.829 | 8.581 | 3.729 | 1.831x |
| 256 | 2 | 4.946 | 6.470 | 6.788 | 4.714 | 1.373x |
| 256 | 3 | 4.045 | 7.910 | 5.476 | 5.844 | 1.354x |
| 256 | 4 | 3.359 | 9.526 | 4.163 | 7.687 | 1.239x |
| 256 | 5 | 3.152 | 10.152 | 3.870 | 8.269 | 1.228x |
| 256 | 6 | 3.416 | 9.368 | 3.718 | 8.606 | 1.089x |
| 256 | 7 | 4.523 | 7.076 | 5.425 | 5.898 | 1.200x |
| 256 | 8 | 2.704 | 11.836 | 2.841 | 11.265 | 1.051x |
| 2048 | 1 | 8.510 | 5.170 | 12.949 | 3.398 | 1.522x |
| 2048 | 2 | 8.959 | 4.911 | 11.320 | 3.887 | 1.263x |
| 2048 | 3 | 6.922 | 6.357 | 8.116 | 5.421 | 1.173x |
| 2048 | 4 | 6.112 | 7.199 | 8.049 | 5.467 | 1.317x |
| 2048 | 5 | 5.015 | 8.774 | 6.129 | 7.179 | 1.222x |
| 2048 | 6 | 5.511 | 7.984 | 5.301 | 8.301 | 0.962x |
| 2048 | 7 | 4.733 | 9.296 | 4.650 | 9.461 | 0.982x |
| 2048 | 8 | 4.335 | 10.151 | 4.663 | 9.435 | 1.076x |

The largest measured gain was at M = 1. GPR was slightly faster at M = 6 and 7 for 2048 entries. Shared-host timing can vary across runs.

## License

MIT. See [LICENSE](LICENSE).
