# spec-tree-verify-kv-compact

MIT-licensed C++20 library for speculative decoding with up to 16 draft nodes
and six accepted tokens. The host engine uses only the standard library.
An optional CUDA backend runs the same KV move schedule on `sm_86`.

## Build and check

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/spec_bench

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug \
  -DSPEC_TREE_KV_SANITIZE=ON -DSPEC_TREE_KV_ENABLE_CUDA=OFF
cmake --build build-asan -j1
ctest --test-dir build-asan -j1 --output-on-failure
```

Use GCC or Clang for ASan + UBSan. With a multi-config generator, select
`--config Release` when building and `-C Release` for CTest. Link
`spec_tree_kv::host` via `add_subdirectory` and include
`<spec_tree_kv/spec_tree_kv.hpp>`. All hot paths use fixed storage or
caller-owned spans. See [the end-to-end test](tests/compact.cpp) for example calls.

## Verification

- `Tree::assign` accepts nodes in any order. The implicit `prefix` has depth
  zero. Each `ancestors(i)` mask includes bit `i` and its draft ancestors.
  The shared prefix is always visible. Indices into the tree must be valid.
- `verify_greedy` takes one target argmax per context. Row zero predicts the
  first token and row `i + 1` predicts children of node `i`. Duplicate proposals
  can extend different paths. The longest matching path wins, with ties
  resolved by the lowest final node ID.
- `verify_stochastic` takes row-major double weights with `vocab` columns,
  `tree.size() + 1` target rows, one proposal row per node, a disjoint
  scratch span of at least `vocab` doubles, and a seeded `Philox` stream.
  Visited rows need finite nonnegative weights with positive finite sums.
  A proposed token must have positive probability in its own row.
- Both verifiers return accepted node IDs in order via `Verification::path()`.
  Append `next_token` as the correction after a mismatch or the bonus at a
  leaf. It has no draft KV slot. Failures preserve the output and RNG.

**Sampling contract.** Generate siblings in increasing node ID order with
randomness independent of verification. Supply each actual conditional draft
law Q, including any exclusions from sampling without replacement. For a
fixed deterministic proposal use a point mass. Start each visited context
with R = P. Accept proposal x with probability min(1, R[x] / Q[x]).
The accepted mass at x is min(R[x], Q[x]), so the missing mass is exactly
max(R − Q, 0). Normalize it on rejection and try the next sibling. Drawing
from the final residual accounts for all remaining mass. This preserves P
at every context up to floating-point precision.

## KV rollback

Number fixed-size physical slots by `page * slots_per_page + offset`.
Keep the live prefix in `[0, prefix_slots)` and reserve the draft and
destination slots exclusively until publication.

1. Call `plan_compaction(prefix_slots, draft, result.path(), occupied, plan)`.
   `draft[i]` is the physical slot for node `i`. A nonzero occupancy byte
   means live. Destinations may be free or owned by the draft. The planner
   checks for collisions and duplicate sources before issuing moves.
2. Apply `compact_kv_slots(pool, slot_bytes, plan)` once per KV pool or layer.
   Copies drain chains in dependency order. Swaps resolve cycles in place.
   Check each status before continuing.
3. After all copies succeed, call `commit_slots(occupied, plan)` once.
   `plan.new_prefix()` includes the accepted tokens. Every draft slot outside
   it becomes free, including vacated sources. Freed bytes are left intact.
   An empty path releases the whole draft.

## CUDA and measurements

CMake probes CUDA by default. With a suitable toolkit, link
`spec_tree_kv::cuda` and include `<spec_tree_kv/cuda.hpp>`. The kernel
translation unit uses CUDA C++17 for older toolkits. Pass the host plan and
device pool to `compact_kv_slots_async`, then synchronize the stream and
check for errors before committing occupancy.

Run `ctest --test-dir build-release -j1 -V -R cuda` or
`./build-release/spec_cuda_bench`. The executables prefer an RTX 3090,
report the actual device, require zero local bytes per thread for both
kernel variants, and skip with exit code 77 if no compatible device is
available. NVCC reports register and memory use through verbose ptxas output.

Benchmarks report median batch time per operation in microseconds over nine
warmed batches. CPU and GPU reuse the same six-token mapping and 4 KiB or
128 KiB slots. CUDA events measure the kernel stream without host transfers.
The host suite checks 28,961 ordered slot subsets, C++ allocations, and four
100,000-trial sampling cases with a chi-square limit of 16.27 for 3 degrees
of freedom. Run CTest with `-V` for the scalar results.
