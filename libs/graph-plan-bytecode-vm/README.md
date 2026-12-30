# graph-plan-bytecode-vm

`graph-plan-bytecode-vm` is a standalone C++20 library for executing a static tensor dispatch plan. A compiler turns a prevalidated plan into one flat bytecode buffer. The interpreter walks fixed-width records and calls a user-supplied function for each dispatch without allocating on the hot path.

## Design

The bytecode starts with a 48-byte little-endian header. Dispatch records are 24 bytes each and binding records are 12 bytes each. A binding carries a tensor identifier, its planned byte offset, and its planned byte size. The compiler checks tensor uniqueness, memory ranges, reference validity, and count limits before emitting the buffer. A deterministic 64-bit fingerprint is stored in the header.

The public API is in `include/graph_plan_bytecode_vm/bytecode_vm.hpp`. `compile_plan` owns the compile-time vector. `inspect_bytecode` validates a serialized buffer. `execute` accepts a `std::span<const std::byte>`, a planned memory base, and a `noexcept` callback. `BindingRange` decodes bindings directly from the flat buffer, so dispatch execution does not create temporary containers.

## Build and test

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure
```

The test suite covers basic execution, malformed buffers, empty and failing dispatches, deterministic bytecode, zero hot-path heap allocations, memory bounds, deterministic arithmetic parity, and the 16-bit binding boundary. An instrumented build can be configured with `-DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer'` and the same build and test commands.

## Benchmark

The benchmark uses a fixed xorshift seed and executes 4,096 compiled dispatches for 4,096 repetitions. It reports total dispatches, elapsed nanoseconds, nanoseconds per operation, throughput in millions of operations per second, and a checksum.

Release measurement from this repository on the verification host:

```text
dispatches=16777216 elapsed_ns=69282087 ns_per_op=4.13 throughput_mops=242.16 checksum=10707546821042982646
```

The executable returns a nonzero status if measured dispatch overhead reaches 20 ns per operation or more.

## License

This project is distributed under the repository's MIT license.
