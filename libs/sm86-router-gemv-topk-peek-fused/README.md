# sm86-router-gemv-topk-peek-fused

MIT-licensed C++20 and CUDA library with no third-party dependencies. One
graph-capturable launch computes both FP32 routers and publishes a single
batch to mapped host memory. A standalone CPU reference implements the same
contract. Both paths use caller-owned storage and fixed-size scratch space.

## Build and verify

Use CMake 3.24+ and a C++20 compiler. CUDA builds need a C++20-capable
toolkit (NVCC 12+). CMake probes for CUDA by default and builds the CPU
targets when the compiler is absent.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j1
ctest --test-dir build -C Release -j1 --output-on-failure
./build/router_cpu_bench
```

For GCC or Clang sanitizers, use a separate build.

```sh
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DROUTER_FUSED_ENABLE_CUDA=OFF -DROUTER_FUSED_SANITIZE=ON
cmake --build build-san -j1
ctest --test-dir build-san -j1 --output-on-failure
```

CUDA CTests check exact IDs, absolute weight error below `1e-4`, tie order,
mapped visibility before synchronization, and one-node graph replay. NVCC
reports resource use and treats spills and local-memory warnings as errors.
The tests also require zero local bytes per thread at runtime. CUDA checks
skip with exit code 77 when a compatible driver or device is absent.

Run `./build/router_cuda_bench` on a 3090 to see mean CUDA event time in
µs/layer over 100 iterations after 10 warmups. It verifies both paths against
the CPU reference. The baseline launches GEMV and selection separately for
each router and writes logits through global memory. Fusion keeps logits
in shared memory with one block per token per router. This limits the grid
to 2–16 blocks, so the latency tradeoff depends on hardware and batch size.

## Routing contract

Link `router_fused` for [the CPU API](include/router_fused/router.hpp) or
`router_fused_cuda` for [both APIs](include/router_fused/cuda.hpp).
`Request` borrows contiguous row-major arrays. Both routers read the same
`[M,5120]` input with independent `[E,5120]` matrices. Use finite data
with finite FP32 dot products, `M=1..8`, and `E=64,256,384`.

- Each router chooses its own scoring mode and nonnegative scaling factor.
  Softmax ranks logits and evaluates stable softmax over the winners, equivalent
  to renormalizing the selected full-softmax probabilities.
- SigmoidBias ranks `sigmoid(logit) + correction_bias[id]`. A null bias means
  zero. Only the unbiased sigmoid values enter weight normalization.
- Equal scores favor the lower expert ID. Each selected set sums to its
  scaling factor within FP32 rounding. CPU and GPU use matching dot reduction
  trees with contraction disabled. Library exponential rounding can differ
  at near-ties.
- `Mailbox::routes` packs `M` rows of `6 + k_peek` eight-byte ID/weight pairs.
  Current routes come first, followed by 6–8 peek routes. Ignore the unused tail.

## Publication and reuse

For host arrays, call `route_cpu(request, mailbox)`. Invalid descriptors
return false and leave the mailbox untouched. For CUDA, allocate a zeroed
`DeviceState` on the device and construct a zeroed `Mailbox` in
`cudaHostAllocMapped` storage before capture. Pass device arrays and the
mailbox alias from `cudaHostGetDevicePointer` to
`launch(request, mapped, state, stream)`. See [setup](support/cuda_fixture.hpp)
and [capture and polling](tests/cuda.cpp).

Each writer uses `st.relaxed.sys.global` stores. After warp synchronization,
block leaders join a system-scope acquire/release atomic chain. The last
arrival resets the counter and publishes the next sequence with
`st.release.sys.global.u32`. The first sequence is 1 and wrap skips zero.
Graph replays advance it on device.

Poll `mailbox.acquire()` for the expected sequence before reading the payload.
Use one ordered producer per state/mailbox pair. Finish consuming the batch
before submitting another write to that slot. Keep all storage alive until
stream completion. Use distinct pairs for concurrent work.
