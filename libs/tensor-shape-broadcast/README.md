# tensor-shape-broadcast

Header-only C++20 tensor layout algebra under the [MIT license](LICENSE). All operations use fixed-size values, allocate no heap memory, and leave tensor storage untouched. The library needs only the standard library.

Add `include/` to your compiler's search path, or use `add_subdirectory(tensor-shape-broadcast)` and link `tsb::tensor_shape_broadcast` in CMake.

```cpp
#include <tensor_shape_broadcast/tensor_layout.hpp>

constexpr auto matrix = tsb::make_contiguous({2, 3, 4}, 4);
constexpr auto bias = tsb::make_contiguous({4}, 4);
constexpr auto reversed = matrix->slice(-1, {}, {}, -1);
static_assert(reversed->offset_bytes({0, 0, 0}).value() == 12);

// The third layout describes a separate, contiguous output buffer.
constexpr auto operands = tsb::broadcast_layouts(*reversed, *bias, *matrix);
constexpr auto loops = tsb::coalesce_dims(*operands);
static_assert(loops && (*loops)[0].rank == 2);
static_assert((*loops)[0].shape[0] == 6 && (*loops)[0].shape[1] == 4);
static_assert((*loops)[1].strides[0] == 0);
```

## Layout and errors

- `TensorLayout` stores `rank`, `shape`, `strides`, `byte_offset` and `elem_size`. Only the first `rank` entries of each array are active. `MAX_RANK` is 8. Rank zero represents one scalar. Any zero extent makes the layout empty.
- Extents, strides, offsets and sizes use signed 64-bit integers. Strides are in **bytes**. `offset_bytes(indices)` is relative to the storage base. `element_offset(indices)` divides that address by `elem_size` and rejects a nonzero remainder. Negative indices and axes count from the end.
- `numel()` counts logical elements. `span_bytes()` measures the smallest covering interval, including gaps, and returns zero for empty views. Reachable bytes must have nonnegative offsets and a representable exclusive end. The caller owns the buffer and checks its capacity.
- Fallible calls return `Expected<T, ErrorCode>`. Check the result with `if (result)` before using `*`, `->` or `value()`. Use `error()` on failure. Arithmetic overflow returns `ErrorCode::Overflow`.

## View operations

- `slice(axis, start, stop, step)` uses Python clipping and exclusive stops. Use `{}` or `std::nullopt` to omit a bound. With a negative step, an omitted stop goes past index zero, while an explicit `-1` names the last element.
- `transpose`, `permute`, `squeeze` and `unsqueeze` preserve storage. `squeeze(axis)` requires a singleton. `is_contiguous()` checks C order, ignoring singleton strides and accepting empty layouts.
- `reshape` accepts one inferred `-1` extent when unambiguous. It splits or merges compatible stride runs, including reversed, stepped and repeated data. Crossing a required loop boundary returns `ErrorCode::NonContiguousReshape`.
- `broadcast_shapes(a, b)` or `broadcast_shapes({a, b, c})` aligns trailing axes. `broadcast_to(layout, shape)` gives expanded axes zero stride. `is_broadcasted()` detects repeated elements on a zero-stride axis of a nonempty layout. Treat expanded inputs as read-only.
- `broadcast_layouts(a, b, out)` returns an array of equal-shaped views. Pass this array or 1–4 equal-shaped layouts to `coalesce_dims`. It removes singleton axes and merges each adjacent pair whose outer stride equals the inner extent times the inner stride for **every** operand. The sequence of address tuples stays identical. All-singleton inputs become scalars and empty inputs become shape `{0}`.

## Build and verify

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_tensor_layout

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_COMPILER=clang++-18 -DTSB_SANITIZE=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

The six suites include exhaustive small slice bounds, exact address comparisons, overflow checks and 20,000 seeded randomized cases. The randomized suite took 0.04 s with GCC 13.3 at `-O3` and 0.14 s with Clang 18.1 ASan + UBSan. The portable arithmetic fallback also passed under Clang. Native MSVC was unavailable for verification.

## Benchmark

One GCC 13.3 `-O3` run on Linux, median of seven batches. Each add uses 32,768 floats, a sliced input and a bias broadcast across the leading axes. The benchmark checks every sum, then times the same runtime-rank kernel before and after coalescing. Planning includes broadcasting and coalescing all three layouts and is timed separately.

| Input shape | Loops | Planning | Original add | Coalesced add | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| 8 × 8 × 8 × 16 × 4 | 5 → 2 | 202.3 ns/op | 20.36 µs | 4.43 µs | 4.59× |
| 4 × 4 × 8 × 8 × 16 × 2 | 6 → 2 | 214.6 ns/op | 66.37 µs | 4.33 µs | 15.32× |

Results depend on hardware, compiler and the original inner loop length.
