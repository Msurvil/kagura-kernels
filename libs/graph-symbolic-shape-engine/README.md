# graph-symbolic-shape-engine

A standalone C++20 library for inferring tensor shapes before graph fusion and
resolving them for memory planning. Expressions, plans and results use fixed
storage. Algebra, inference and resolution allocate no heap memory.

## Example

```cpp
#include <symshape/shape.hpp>

int main() {
    using namespace symshape;
    const Dim features[]{B, S + 1 + S, 1, H};
    const Dim weights[]{2 * S + 1, 8, 64};
    const auto plan = broadcast(features, weights);
    if (!plan) return 1;

    // The sequence axes simplify to the same expression.
    // The last axis has output 64, provided H is 1 or 64.
    const auto shape = plan.value.resolve({2, 3, 64});
    if (!shape) return 2;
    const auto count = shape.value.elements();  // [2, 7, 8, 64]
    return count && count.value == 7168 ? 0 : 3;
}
```

Use `add_subdirectory(path/to/graph-symbolic-shape-engine)` and link your
target with `target_link_libraries(my_app PRIVATE symshape::symshape)`.
The library needs only the C++20 standard library.

## Semantics

- `Dim{b,s,h,c}` represents `b*B + s*S + h*H + c`. Addition and subtraction
  combine signed 64-bit coefficients. Multiplication requires a constant
  operand after simplification. Integer division must divide every term exactly.
  Invalid operations propagate through `Dim::error()`.
- `Bindings{b,s,h}` supplies nonnegative values. Resolve a dimension with
  `expr.resolve(values)` or a shape with `symshape::resolve(dims, values)`.
  Products and sums use two unsigned words per sign so cancellation precedes
  the final range check. Each extent must fit in `[0, INT64_MAX]`.
- Shapes have up to eight axes. Rank zero is a scalar with one element.
  `elements()` checks the product against `UINT64_MAX`. A zero extent gives
  zero elements even if a preceding product would overflow.
- Check a `Result<T>` before reading `.value`. On failure, `.error` gives the
  reason and `.axis` gives the zero-based output axis, or `no_axis` for a
  whole-operation error. The views from `axes()` and `extents()` borrow
  storage from their owning plan and shape.

## Broadcast inference

`broadcast(lhs, rhs)` aligns trailing axes and pads missing axes with ones.
Equal dimensions collapse. A one yields its partner, including zero. Inference
uses coefficient signs and common divisors to rule out impossible equalities.
These checks are conservative. A plan can still fail for particular bindings.
It owns its expressions and can be reused with new bindings.

| Inputs | Rule | `inferred()` | Runtime requirement |
| --- | --- | --- | --- |
| `S+S`, `2*S` | direct | `2*S` | Valid extent |
| `B`, `4` | check | `4` | B equals 1 or 4 |
| `B`, `H` | select | `std::nullopt` | Equal or either equals 1 |
| `2*B`, `2*S+3` | rejected | — | Incompatible for all bindings |

Keep the plan's guards even when every output expression is known.

## Build and verify

Use CMake 3.21 or newer. The commands below use the workspace's build
scheduler. Outside this workspace, omit the `oss-build-slot` prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/bench_resolve

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DSYMSHAPE_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

The sanitizer option enables ASan and UBSan with GCC or Clang. For a
multi-configuration Windows build, add `--config Release` when building and
`-C Release` when testing. Run `build-rel/Release/bench_resolve.exe`.

## Benchmark

`bench/resolve.cpp` generates 4,096 bindings with seed `20261229`, checks
them against direct arithmetic and times 256 passes per sample. Results are
medians of seven samples of 1,048,576 operations. One operation resolves
either a single affine expression or a complete precomputed rank-four
broadcast plan. Timings include result checks and checksum accumulation.

Measured on Linux x86-64 with GCC 13.3 in Release mode. Timing varies by
machine and load. Checksums should repeat for the same workload.

| Operation | Median ns/op | Million ops/s | Checksum |
| --- | ---: | ---: | ---: |
| Affine dimension | 7.03 | 142.30 | 4481532928 |
| Rank-four broadcast | 31.32 | 31.93 | 6621148672 |

## License

[MIT](LICENSE)
