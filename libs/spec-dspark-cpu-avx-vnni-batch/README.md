# spec-dspark-cpu-avx-vnni-batch

MIT-licensed C++20 speculative draft-head simulator for x86-64 Linux and Windows.
Requires CMake 3.20+ and a C++20 toolchain with AVX-VNNI intrinsics. No external
libraries, model files or downloads are needed.

## Build and test

Linux with GCC 13 or Clang 18

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_dspark_cpu --rounds=64

cmake -S . -B build-sanitize -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=RelWithDebInfo -DDSPARK_SANITIZE=ON
cmake --build build-sanitize -j1
UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

Windows with current Visual Studio 2022 MSVC and the x64 C++ tools

```powershell
cmake -S . -B build-win -G "Visual Studio 17 2022" -A x64
cmake --build build-win --config Release -j1
ctest --test-dir build-win -C Release -j1 --output-on-failure
.\build-win\Release\bench_dspark_cpu.exe --rounds=64
```

Dispatch checks CPUID and OS support for XMM/YMM state. Only the SIMD translation
units use AVX2 compilation flags. The AVX-VNNI unit uses the VEX intrinsic
`_mm256_dpbusd_avx_epi32`. An unavailable forced backend throws, and CTest
reports unavailable backend parity tests as skipped.

## Model and rollouts

Link the `dspark` target and include [dspark/dspark.hpp](include/dspark/dspark.hpp).
Share the immutable model across callers and give each caller a workspace.
Construction allocates weights, scratch space and workers. Valid inference calls
reuse them, including on the first call.

```cpp
dspark::DraftModel model({1, 4096});
dspark::DraftWorkspace work({2, 0});  // two allowed CPUs
dspark::State input{};
input[0] = 1.0f;
auto best = model.step(work, input, 8);
auto chain = model.rollout_chain(work, input, {6, 0.005f});
auto tree = model.rollout_tree(work, input, {3, 16});
```

- Each of 1–2 residual layers applies RMSNorm, two 5120→1024 projections,
  SwiGLU and a 1024→5120 projection. Final RMSNorm feeds a Q8_0 head over
  4096–16384 shortlist IDs. Top-1 through Top-8 use exact ranking, lower ID
  first on ties. Softmax includes every shortlist logit.
- Weights are deterministic and synthetic. Q8_0 uses 32 signed bytes per
  block with a binary16 scale expanded once. BF16 uses FP32 accumulation.
  The IQ1_S simulation packs 256 weights into 50 bytes with an original
  2048-entry ternary grid. Its codes are specific to this simulator.
- A rotated, dequantized LM row supplies the selected token's embedding.
  `next_input` combines it with the last normalized state for manual replay.
  `rollout_chain` accepts K from 4 to 8. It discards the first token below
  threshold and charges that evaluation. `RolloutStats` estimates time saved
  from skipped steps and observed cost per evaluation.
- `rollout_tree` emits up to 16 nodes breadth-first at fanout 2 or 3.
  Parent −1 represents the implicit root. Log probabilities are per edge.

## Benchmark and CPU placement

For a 20-core 265K with trailing E-cores, run
`bench_dspark_cpu --reserve=4 --rounds=64 --backend=vnni`. The single-step
target is under 1.5 ms with the default one-layer Q8_0 model and 4096 tokens.
Use `--mixed --layers=2 --vocab=16384` for IQ1_S gate, BF16 up and Q8_0 down.
Backends are `auto`, `scalar`, `avx2` and `vnni`.

`--reserve=N` excludes the highest N allowed logical CPU IDs. Check the
machine's core numbering before assuming those IDs are E-cores. `--threads=N`
includes the caller and defaults to all remaining CPUs. Workers stay pinned
and park between rounds. Each round restores the caller's prior affinity.
Windows uses the process mask within one processor group. Linux uses the
creating thread's allowed mask.

Timing excludes construction and warmup. The benchmark measures a Top-8 step,
full 4/6-step chains, and paired 6-step trials with and without early stopping
on identical inputs and temperatures. Speedups reflect elapsed time and can
vary with scheduling. A strict threshold can reject every proposed token.
