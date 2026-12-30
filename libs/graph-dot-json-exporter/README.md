# graph-dot-json-exporter

Export a compute graph to Graphviz DOT or compact JSON with a C++20 static library. The exporter uses only the standard library. Both formats preserve input order, repeated edges, self-loops and cycles.

## Use

Add the project with `add_subdirectory(graph-dot-json-exporter)` and link your target to `graph_export::graph_export`.

```cpp
#include <graph_export/exporter.hpp>
#include <array>
#include <iostream>

int main() {
    namespace ge = graph_export;
    const ge::Node nodes[] = {
        {"input", "Input", 4096},
        {"hidden", "Relu", 4096, 128, 0, 7}
    };
    const ge::Edge edges[] = {{0, 1}};
    const ge::GraphView graph{"step", nodes, edges};

    std::array<char, 1024> buffer{};
    const auto result = ge::serialize(graph, ge::Format::json, buffer);
    if (!result) return 1;
    std::cout << std::string_view(buffer.data(), result.bytes);
    return 0;
}
```

Use `ge::Format::dot` for a directed graph with readable labels and numeric attributes. Node IDs are zero-based array indices, written as `n0`, `n1`, … in DOT. Edges carry `from`, `to`, `from_port` and `to_port`. Ports default to zero.

The graph borrows the node and edge arrays and all UTF-8 strings. Keep them alive and unchanged during each call, with the destination in separate storage. Both functions are `noexcept` and use constant auxiliary space with zero heap allocations.

- `measure(graph, format)` returns the exact byte count for sizing a buffer. Call `serialize` directly when reusing storage.
- Successful output includes one final LF and no NUL terminator. On `Error::insufficient_space`, the buffer holds a prefix and `result.bytes` gives the required size. Retry before consuming the document.
- Invalid formats, malformed UTF-8, out-of-range endpoints and memory arithmetic overflow leave the destination untouched. These errors and document size overflow report zero bytes.
- JSON escapes control characters. DOT labels use line breaks for LF and show other ASCII controls as literal `\u00xx` text. Quotes and backslashes are escaped in both formats.

## Memory and fusion

JSON has top-level `name`, `memory`, `nodes` and `edges` fields. Nodes carry `id`, `name`, `op`, `output_bytes`, `workspace_bytes`, `arena_offset_bytes` and `fusion_group`. An absent offset or group becomes JSON `null` and is omitted from DOT. Zero is valid for either field.

| Graph memory field | Calculation |
| --- | --- |
| `total_output_bytes` | Sum of all node outputs, counting each use of shared storage |
| `max_workspace_bytes` | Largest individual node workspace |
| `arena_extent_bytes` | Largest offset plus output size among nonempty placed outputs, or zero if none |

For example, two 64-byte outputs at offset 16 contribute 128 output bytes and require an arena extent of 80 bytes. The exporter describes supplied placements. It does not infer lifetimes or peak live memory. Byte counts are unsigned 64-bit decimal integers. Use an integer-aware JSON reader for values above 2⁵³ − 1.

## Build and verify

Use CMake 3.21+ with a C++20 compiler. The commands below use the workspace build wrapper. Omit the `oss-build-slot` prefix on standalone systems without it.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/bench_serialize

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DGRAPH_EXPORT_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

On Windows with MSVC 19.44 and a multi-configuration generator, build with `--config Release`, test with `-C Release` and run `build-rel/Release/bench_serialize.exe`. The combined ASan and UBSan option targets GCC and Clang on Linux.

## Benchmark

`bench/serialize.cpp` uses a fixed seed of 1729 with `std::mt19937` to build 10,000 nodes and 19,997 edges. Each format gets five warmups and 51 timed calls. The median includes validation and serialization into a reused buffer. Graph creation, sizing, allocation and I/O are outside the timed interval.

One Linux x86-64 Release run with GCC 13.3.0 produced the following results. Timings vary with CPU and system load.

| Format | Bytes/graph | Median ms/graph | Nodes/s | MiB/s |
| --- | ---: | ---: | ---: | ---: |
| DOT | 2,817,601 | 2.070 | 4,830,514 | 1,297.99 |
| JSON | 2,383,931 | 1.471 | 6,800,010 | 1,545.98 |

## License

[MIT](LICENSE)
