# train-dataset-manifest-ledger

A standalone C++20 library for tracking immutable training corpus snapshots. It records shard metadata, audits quality tier changes and verifies lineage with SHA-256 and binary Merkle trees. The library uses only the standard library. See [LICENSE](LICENSE) for the MIT terms.

## Quick start

Use CMake 3.21 or newer. Add the repository with `add_subdirectory(train-dataset-manifest-ledger)` and link your target to `tdml::tdml`.

```cpp
#include <tdml/json.hpp>
#include <vector>

int main() {
    std::vector<tdml::Shard> shards{{
        "part-01", "train/01.txt", 4, 1, tdml::sha256("cat\n"),
        "pending", "batch-A", "2026-03-08T10:00:00Z"
    }};
    tdml::ManifestLedger ledger;
    ledger.append(shards);
    shards[0].quality_tier = "approved";
    const auto& current = ledger.append(shards);

    const auto changes = ledger.diff(1, 2);
    const auto proof = current.tree().proof_for("part-01");
    const auto anchor = ledger.head_sha256();
    const auto restored = tdml::from_ndjson(tdml::to_ndjson(ledger));
    return changes.size() == 1 && changes[0].kind == tdml::ChangeKind::TierChanged
        && restored.verify(anchor)
        && tdml::verify_proof(shards[0], proof, restored.at(2).dataset_merkle_root())
        ? 0 : 1;
}
```

`append` copies the records, validates them and sorts by the UTF-8 bytes of each unique shard ID. Versions start at 1. References into earlier snapshots stay valid across appends. Each snapshot stores all its records and tree levels. Empty snapshots and identical consecutive datasets are valid.

- `at(version)` and `find(manifest_digest)` locate snapshots. A missing hash returns `nullptr`. Invalid versions, proof indices and unknown shard IDs throw `std::out_of_range`.
- `is_ancestor(a, b)` checks strict ancestry in this linear history. `ancestors(b)` returns parent hashes newest first.
- `diff(a, b)` merges two sorted snapshots in linear time. Each event carries the ID and old and new tiers. An absent tier is empty. A tier change produces `TierChanged`. If another field also changes, `Modified` appears first. IDs present on just one side produce `Added` or `Removed`.
- `tree().proof(index)` uses the sorted, zero-based index. Proof generation and verification take O(log N) tree steps. Verification also hashes the supplied record. Both use fixed space for up to 64 sibling digests and perform no heap allocations.

**Trust boundary.** Save `head_sha256()` independently with the training run. The ledger checks records, cached tree nodes, roots, versions and parent links with `verify()`. Use `verify(saved_head)` to also detect truncation or a recomputed replacement history. A proof needs a trusted root. To check the underlying files, hash their bytes with `Sha256::update` and compare `digest()` with each stored `sha256`. The library performs no file I/O.

## Canonical format 1

`to_json` writes an array of snapshots. `to_ndjson` writes one snapshot per line with a final LF, or zero bytes for an empty ledger. Preserve bytes using binary file mode. Both readers enforce exact key order, punctuation, sorting and hash consistency. `shard_to_json` and `shard_from_json` handle a single record. Malformed input throws `std::invalid_argument`.

Snapshot keys are `format`, `version`, `prev_manifest_sha256`, `dataset_merkle_root`, `manifest_sha256`, `shards`. Shard keys in order are `shard_id`, `path_rel`, `byte_size`, `record_count`, `sha256`, `quality_tier`, `source_tag`, `created_utc`.

- Use nonempty UTF-8 strings without control characters. Only quotes and backslashes are escaped. No Unicode normalization or extra whitespace is applied.
- Paths use forward slashes and exclude empty components, `.`, `..`, colons and backslashes. UTC timestamps use `YYYY-MM-DDTHH:MM:SSZ` with years 0001–9999 and seconds 00–59.
- Numbers use unsigned 64-bit decimal without leading zeros. Digests use 64 lowercase hexadecimal characters.

### Hash construction

Let `H` be FIPS 180-4 SHA-256. Each leading domain tag is one byte. Encode integers as eight big-endian bytes, strings as their encoded byte count followed by raw UTF-8, and digests as 32 raw bytes. The plus signs below denote concatenation.

| Value | Hash input |
| --- | --- |
| Leaf | `00 + eight encoded shard fields in key order` |
| Parent | `01 + left digest + right digest` |
| Dataset root | `02 + shard count + top digest` |
| Manifest | `03 + version + previous manifest digest + dataset root` |

Hash each input once with `H`. Duplicate the last node of each odd level with more than one node. For one shard the leaf is the top digest. For zero shards omit the top digest. The first previous digest and the empty ledger head are 32 zero bytes.

## Build and verify

The commands use the local `oss-build-slot` scheduler. Omit that prefix on hosts without it. For multi-configuration builds select Release with `--config Release` and run CTest with `-C Release`.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/test_tamper --exhaustive
./build-rel/ledger_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DTDML_SANITIZE=ON -DTDML_BUILD_BENCH=OFF
oss-build-slot cmake --build build-asan -j1
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

The eight CTests cover hashing, proof shape, lineage, schema validation, serialization, tampering, independent digest vectors and heap allocation counts. The optional exhaustive run substitutes every other byte value at each position of a three-snapshot history in both formats.

## Release benchmark

The benchmark uses two deterministically permuted snapshots of 12,001 shards each. Each round builds both, runs 30 diffs, generates and verifies every proof in the second snapshot, then audits the chain. Input generation and proof buffer allocation are outside the timers. Latency is the verification batch time divided by the proof count.

Measured medians over five rounds on Linux x86-64, Ryzen 7 5800X, GCC 13.3, Release. Each diff produced 2,401 events.

| Operation | Throughput | Per proof |
| --- | ---: | ---: |
| Build snapshots | 634,791 shards/s (52.89 snapshots/s) | |
| Diff snapshots | 3,068.11 diffs/s | |
| Generate proofs | 7,035,965 proofs/s | |
| Verify proofs | 137,070 proofs/s | 7.296 µs |
| Audit chain | 835,142 shards/s | |

The expected final head is `2d4fe7660b4d496a21e0acdba6449e3d55a0b8be8c6678682d644a4e64faf105`.
