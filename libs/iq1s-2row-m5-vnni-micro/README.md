# iq1s-2row-m5-vnni-micro

MIT-licensed C++20 CPU kernels for one MoE expert with 1–8 tokens. The static
library uses the standard library and platform threads. No model runtime,
third-party packages or code generation are required.

## Build and test

Use CMake 3.20+ and a compiler with VEX AVX-VNNI intrinsics on x86-64.
The configure check verifies the instruction encoding without executing it.
Runtime dispatch checks CPUID and OS YMM state, selecting AVX-VNNI, AVX2 or
scalar. Explicit requests for unavailable backends return `false`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build -j1 --output-on-failure
./build/bench_iq1s_2row --threads 4 --repeats 7

cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DIQ1S_SANITIZE=ON
cmake --build build-san -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-san -j1 --output-on-failure
```

For current Visual Studio 2022 MSVC x64, use a Developer PowerShell.

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release -j1
ctest --test-dir build -C Release -j1 --output-on-failure
.\build\Release\bench_iq1s_2row.exe --threads 4
```

## Layout and calls

Link `iq1s` and include [iq1s/iq1s.hpp](include/iq1s/iq1s.hpp). Views and
scratch are non-owning. Use separate buffers and one caller per executor.
Construct an `Executor(num_threads)` once, or omit it for serial execution.

- Each row holds `blocks_for(cols)` consecutive 50-byte little-endian IQ1_S
  blocks. Each block stores a binary16 scale, 32 low index bytes and eight
  16-bit headers. The 8 KiB, 64-byte-aligned [pairs table](src/pairs.inc)
  packs the standard MIT-licensed ggml grid as biased nibbles in index order.
- Call `quantize` per finite input token. It pads the last Q8_K block with
  zeros and fills all 16 sums. Both `gemv_1row` and `gemv_2row` take
  token-major Q8_K blocks and write token-major FP32 outputs.
- `forward` takes FP32 input and output of shape `[M,H]`. Store W13 as
  `[2*I,H]` with alternating Gate and Up rows, and W2 as `[H,I]`. Provide
  `M * blocks_for(max(H,I))` Q8_K blocks and `M * I` floats for scratch.
  Gate and Up feed SiLU and multiplication immediately. The Down projection
  reuses the quantization buffer. An odd final row uses the one-row kernel.

The two-row loop shares each activation load. M=5 uses ten YMM accumulators.
M=6–8 uses two register tiles with a shared decode. For each 32-weight group
the unsigned dot uses `(ternary + 1) * odd_scale`. In units of one eighth,
the correction factor is `(-8 ± 1) * odd_scale`. One `vpmaddwd` per row and
token applies all eight corrections before reduction and FP32 block scaling.

## Measuring throughput

The benchmark cycles through 24 distinct H=5120, I=2304 experts (158.20 MiB)
by default. Use `--experts` for a larger working set, especially on CPUs with
large last-level caches. The minimum exceeds 128 MiB. The default thread
sweep uses one thread and up to eight hardware threads. `--backend` accepts
`auto`, `scalar`, `avx2` or `vnni`.

Times are medians of whole sweeps with alternating A/B order. They include
quantization, SiLU and worker synchronization. GB/s counts packed weight bytes
per second. Speedup is one-row time divided by two-row time. The benchmark
checks bitwise equality and reports minimum A/B cosine. CTest separately
checks per-token cosine ≥ 0.9995 against unquantized FP32 projections, exact
agreement across available backends, and zero hot-path C++ allocations.

One Linux AVX2 run on a four-vCPU Ryzen 7 5800X VM with GCC 13.3 `-O3`
and seven sweeps gave the following results. All A/B cosines were 1.0.

| Threads | M | 1-row ms/expert | 2-row ms/expert | 1-row GB/s | 2-row GB/s | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 2.988780 | 2.538902 | 2.313 | 2.722 | 1.177194x |
| 1 | 4 | 4.176678 | 3.854603 | 1.655 | 1.793 | 1.083556x |
| 1 | 5 | 4.218588 | 3.646686 | 1.638 | 1.895 | 1.156828x |
| 1 | 8 | 5.628438 | 4.816064 | 1.228 | 1.435 | 1.168680x |
| 4 | 1 | 0.888792 | 0.749679 | 7.777 | 9.220 | 1.185563x |
| 4 | 4 | 1.265302 | 1.211566 | 5.463 | 5.705 | 1.044353x |
| 4 | 5 | 1.456719 | 1.278985 | 4.745 | 5.404 | 1.138965x |
| 4 | 8 | 1.993767 | 1.705368 | 3.467 | 4.053 | 1.169113x |
