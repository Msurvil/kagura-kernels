# sm86-spec-verify-logit-diff

MIT-licensed C++20 speculative decoding with a scalar CPU oracle and optional CUDA kernels for `sm_86`. No third-party libraries. One CUDA launch verifies a batch, selects the next token, and generates rollback masks without allocating scratch space. Each sequence uses one block, with one warp per target row. The sampling kernel then shares the chosen row across the block. Both backends specialize `M = 5` and support `M = 1..8`.

## Build and test

Use CMake 3.25+ and a C++20 compiler. CUDA is detected by default and requires a C++20-capable NVCC. The commands use this workspace's `oss-build-slot` semaphore. Outside this workspace, omit that prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/bench_cpu
```

For a GCC or Clang sanitizer build, use a separate directory with `-DCMAKE_BUILD_TYPE=Debug -DENABLE_CUDA=OFF -DENABLE_SANITIZERS=ON`. With multi-configuration generators, add `--config Release` to the build and `-C Release` to CTest.

When NVCC is found, CTest includes CUDA parity, graph replay, local memory, Monte Carlo and benchmark tests. Run `./build-rel/bench_cuda` for the timing table. Device tests skip with exit code 77 when no compatible device or driver is available. If present, `cuobjdump` checks all eight kernel variants even without a GPU.

## Interface

Link `spec_verify` for CPU use or `spec_verify_cuda` for both backends. All buffers are contiguous and caller-owned. Use separate output storage.

```cpp
#include <spec_verify/verify.hpp>

int main() {
    using namespace spec_verify;
    float p[] = {1, 0,  0, 1,  0, 1};
    float q[] = {1, 0,  1, 0};
    std::int32_t tokens[] = {0, 0};
    Result out{};
    Batch b{.target = p, .draft = q, .proposals = tokens, .results = &out,
            .batch_size = 1, .steps = 2, .vocab_size = 2,
            .format = Format::probabilities};
    return verify(b) && out == Result{1, 1, 0b10} ? 0 : 1;
}
```

| Field | Shape | Contents |
|---|---|---|
| `target` | B × (M+1) × V | One target row per proposal and a final bonus row |
| `draft` | B × M × V | Proposal distributions, optional for greedy |
| `proposals` | B × M | Zero-based token IDs |
| `slots` | B × M | Optional distinct physical slot IDs 0–63 per sequence |
| `results` | B | One `{accepted_count, bonus_token, rollback_mask}` per sequence |
| `sequence_ids` | B | Optional 64-bit Philox stream IDs overriding `sequence_base + item` |

B is batch size, M is `steps`, and V is vocabulary size. Emit the accepted prefix followed by the bonus token. Bit `slots[i]` (default bit `i`) is set for every proposal at or after the first rejection. Full acceptance returns mask zero.

- `Mode::greedy` uses target argmax with lowest-ID tie breaking. The bonus comes from the first mismatching row or the final row.
- `Mode::sample` assumes each proposal was drawn from its conditional draft distribution Q. Accept token x with probability min(1, P(x)/Q(x)). At rejection sample the normalized positive part of P−Q. Accepted mass min(P,Q) plus this correction's unconditional mass max(P−Q,0) recovers P. After full acceptance sample the final target row.
- `Format::logits` uses max-shifted softmax and permits negative infinity as a mask. `Format::probabilities` normalizes finite nonnegative weights. Both use float inputs and double accumulation. Floating-point reduction order and exponential rounding can change sampled results at a decision boundary.
- Invalid metadata returns `false` or `cudaErrorInvalidValue` without writing outputs. An invalid visited row, out-of-range visited token, zero computed draft mass for a proposal, or invalid slot map produces `invalid_result` (`{-1,-1,0}`). Each row needs positive total mass. The GPU can read all rows, including the suffix after rejection.

For CUDA include `<spec_verify/cuda.hpp>`, call `check_kernels()` outside capture on the current device, and check for `cudaSuccess`. This enforces `cudaFuncGetAttributes` reporting zero local bytes. Pass device pointers to `launch(b, stream)` and synchronize the stream before host consumption. The graph test checks for a single kernel node.

Philox-4x32-10 uses the seed as key and separates stream, step, and draw purpose. Use fresh stream IDs for independent calls. Captured scalar arguments are fixed, so update the device `sequence_ids` buffer before each replay that needs fresh draws.

## Verification and measurements

GCC 13.3 Release and Clang 18 ASan/UBSan passed all 12 CPU tests, including an allocation audit. For each format, 100,000 independently generated proposals gave 38,091 accepts (38,000 expected). Pearson χ² was 2.135 for the first emitted token and 1.145 for the all-accepted bonus, below 20.515 at 5 degrees of freedom and α = 0.001.

Single-thread CPU measurements on an AMD Ryzen 7 5800X with GCC 13.3 Release and V = 32,768. Times are medians of nine warmed groups. Effective GB/s counts input distribution bytes once per batch, excluding rereads and transfers. Rejection is forced at the last proposal.

| B | M | Mode and input | Path | µs/batch | GB/s |
|---:|---:|---|---|---:|---:|
| 1 | 1 | Sample weights | Accept | 67.839 | 5.796 |
| 1 | 5 | Greedy logits | Accept | 85.001 | 9.252 |
| 1 | 5 | Sample weights | Accept | 246.808 | 5.842 |
| 1 | 5 | Sample weights | Reject | 247.223 | 5.832 |
| 1 | 5 | Sample logits | Accept | 1680.781 | 0.858 |
| 1 | 5 | Sample logits | Reject | 1913.162 | 0.754 |
| 1 | 8 | Sample weights | Accept | 373.312 | 5.969 |
| 8 | 5 | Sample weights | Accept | 1952.582 | 5.907 |

NVCC 12.9.86 compiled all eight `sm_86` variants with zero local bytes, zero stack bytes and no spills. The build host had no NVIDIA driver or device, so runtime CUDA parity, graph replay and GPU timings remain unverified. The GPU benchmark uses CUDA events around 50 launches per group after five warmups.
