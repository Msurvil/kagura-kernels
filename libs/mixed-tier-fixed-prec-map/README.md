# mixed-tier-fixed-prec-map

A standalone MIT C++20 library for deterministic `(layer, expert_id) → precision tier` routing. A builder freezes a complete assignment. Lookups read immutable packed words and never evict entries, change tiers, allocate, or lock. No runtime dependencies beyond the C++ standard library are required.

## Use

Add the directory with `add_subdirectory(mixed-tier-fixed-prec-map)` and link your target with `target_link_libraries(my_target PRIVATE fpm::fpm)`.

```cpp
#include <fpm/fixed_precision_map.hpp>
#include <array>

int main() {
    constexpr std::array<std::uint64_t, 3> costs{256, 512, 1024};
    fpm::Builder builder(2, 4, costs, 2048);
    builder.set(0, 1, 1).set(0, 2, 2);
    const auto map = builder.build();

    const auto bytes = map.serialize();
    const auto peer = fpm::FixedPrecisionMap::deserialize(bytes);
    if (peer.fingerprint() != map.fingerprint()) return 1;

    std::array<fpm::Expert, 8> keys{{{0,0}, {0,1}, {0,2}, {0,3},
                                    {1,0}, {1,1}, {1,2}, {1,3}}};
    std::array<fpm::Tier, 8> tiers{};
    if (!peer.lookup_batch(keys, tiers)) return 2;
    return tiers[2] == 2 && peer.lookup(0, 2) == 2 ? 0 : 3;
}
```

- Layers, experts and tiers are zero-based. The product of the two positive dimensions must fit in 32 unsigned bits. Provide 1–16 byte costs, one per tier. Each assignment contributes its tier's cost to its layer. Entries default to tier 0 and the last assignment wins.
- The optional uniform byte cap defaults to `UINT64_MAX`. Override it with `set_layer_budget(layer, bytes)`. Each `build()` checks the final sums, freezes a separate snapshot and leaves the builder reusable. `layer_bytes(layer)` sums one row.
- `lookup(layer, expert_id)` is branchless and requires valid coordinates. Use `at()` for checked access. `lookup_batch` accepts 8–64 keys and a disjoint output span with at least that many slots. Invalid keys, sizes or backend requests return `false` without writing. Successful calls preserve input order.
- `BatchBackend::automatic` uses AVX2 when available, with a scalar tail. Select `scalar` or `avx2` explicitly for parity checks. An unavailable AVX2 request fails. `avx2_available()` accounts for the build, CPU and operating system.
- Share a constructed map by const reference across threads and keep it alive until reads finish. Copies share the packed storage. The map and its storage each start on a 64-byte boundary. Storage takes one 32-bit word per 16 entries for 1–4 tiers or per 8 entries for 5–16 tiers, rounding up once for the whole map.
- `fpm::diff(a, b)` returns changed keys and their before/after tiers in layer-major order. Dimensions and tier costs must match. `to_json()` writes compact integer JSON with fixed key order and a row per layer. `to_text()` writes the FPM1 dimensions, tier costs and numbered rows with LF endings. Both exports are locale independent.
- Checked coordinates and tier IDs throw `std::out_of_range`. Invalid topology, incompatible diffs and malformed files throw `std::invalid_argument`. Budget violations and overflowing byte sums throw `std::length_error`.

## FPM1 wire format

All unsigned integers are little-endian. Let `T` be the tier count, `B` the bit width, `H = 16 + 8T` and `P = ceil(num_layers × num_experts × B / 8)`.

| Offset | Bytes | Contents |
|---|---:|---|
| 0 | 4 | ASCII `FPM1` including format version |
| 4 | 1 | B, 2 for T ≤ 4 and 4 otherwise |
| 5 | 1 | T |
| 6 | 2 | Zero |
| 8 | 4 | Layer count |
| 12 | 4 | Experts per layer |
| 16 | 8T | Byte costs in tier ID order |
| H | P | Packed tier IDs, low bits first, no row padding |
| H + P | 32 | SHA-256 digest of the preceding H + P bytes |
| H + P + 32 | 4 | CRC32C of all preceding bytes, including the digest |

Unused high bits of the last byte must be zero. CRC32C uses reflected polynomial `0x82f63b78` with initial and final XOR `0xffffffff`. Loading checks the exact size, canonical encoding, both checksums, tier IDs and row totals. Budgets are local builder policy and are omitted from the file.

Building and loading take linear time. Processes can compare the cached 32-byte `fingerprint()` in O(1), or exchange the 64 lowercase digits from `fingerprint_hex()`. Use a trusted expected digest when the source is untrusted. A file's own checksums cannot establish its origin.

## Build and verify

Use CMake 3.20+ with a C++20 compiler. The commands use this workspace's `oss-build-slot` prefix for build scheduling. Omit the prefix on a standalone installation.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/prec_map_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DFPM_ENABLE_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For a multi-configuration generator use `--config Release` when building and `-C Release` when testing. Sanitizers require GCC or Clang. Set `FPM_ENABLE_AVX2=OFF` to build only scalar code. Tests and the benchmark default to off when included as a subdirectory. The eight tests cover packing and diffing, budgets and bounds, batch parity, independent binary fixtures, corruption, exports, allocation counting and concurrent reads.

## Measured performance

Linux x86-64, Ryzen 7 5800X, GCC 13.3 Release, one thread. Each cell gives **Mlookups/s / ns per lookup**. Times are amortized over independent queries. The single path assumes valid keys. Both batch paths include bounds validation.

| Path | Pairs | 40×128, 2 bits | 64×256, 2 bits | 40×128, 4 bits | 64×256, 4 bits |
|---|---:|---:|---:|---:|---:|
| single | 1 | 1223.23 / 0.8175 | 1233.90 / 0.8104 | 1235.47 / 0.8094 | 1228.28 / 0.8141 |
| scalar | 8 | 765.59 / 1.3062 | 762.52 / 1.3114 | 757.09 / 1.3208 | 752.12 / 1.3296 |
| scalar | 16 | 872.39 / 1.1463 | 863.07 / 1.1587 | 866.52 / 1.1540 | 853.65 / 1.1714 |
| scalar | 32 | 907.08 / 1.1024 | 895.60 / 1.1166 | 902.75 / 1.1077 | 894.88 / 1.1175 |
| scalar | 64 | 920.38 / 1.0865 | 919.42 / 1.0876 | 917.50 / 1.0899 | 905.69 / 1.1041 |
| AVX2 | 8 | 773.88 / 1.2922 | 773.03 / 1.2936 | 773.36 / 1.2931 | 766.54 / 1.3046 |
| AVX2 | 16 | 906.85 / 1.1027 | 900.13 / 1.1110 | 904.48 / 1.1056 | 901.91 / 1.1088 |
| AVX2 | 32 | 1154.21 / 0.8664 | 1155.32 / 0.8656 | 1152.54 / 0.8677 | 1152.40 / 0.8678 |
| AVX2 | 64 | 1298.49 / 0.7701 | 1287.36 / 0.7768 | 1286.00 / 0.7776 | 1293.58 / 0.7730 |

The benchmark uses 4 or 16 tiers and 16,384 fixed-seed pseudorandom keys repeated 64 times per sample. It reports the median of nine timed samples after one warm-up. It checks all 1,048,576 outputs per sample outside the timer. These results reflect a warm map and will depend on the host.
