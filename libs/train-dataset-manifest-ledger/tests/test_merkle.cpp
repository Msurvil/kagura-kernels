#include "support.hpp"

#include <bit>
#include <limits>

using namespace tdml;
using test::check;

int main() {
    const MerkleTree empty{std::span<const Shard>{}};
    check(empty.verify());
    test::rejects<std::out_of_range>([&] { (void)empty.proof(0); });
    check(!verify_proof(test::shard(0), {}, empty.root()));

    for (std::size_t n = 1; n <= 129; ++n) {
        const MerkleTree tree(test::records(n));
        check(tree.verify());
        test::rejects<std::out_of_range>([&] { (void)tree.proof(n); });
        test::rejects<std::out_of_range>([&] { (void)tree.proof_for("missing"); });
        for (std::size_t i = 0; i < n; ++i) {
            const auto& shard = tree.shards()[i];
            const auto proof = tree.proof_for(shard.shard_id);
            check(proof.leaf_count == n && proof.leaf_index == i);
            check(proof.depth == static_cast<std::size_t>(std::bit_width(n - 1)));
            check(verify_proof(shard, proof, tree.root()));
        }
    }

    const MerkleTree tree(test::records(9));
    const auto& last = tree.shards().back();
    const auto proof = tree.proof(8);
    check(proof.depth == 4);
    auto corrupted = proof;
    const auto fails = [&] { check(!verify_proof(last, corrupted, tree.root())); };
    for (std::size_t level = 0; level < proof.depth; ++level) {
        for (auto& byte : corrupted.siblings[level]) {
            byte ^= 1;
            fails();
            byte ^= 1;
        }
    }
    corrupted.depth = 3;
    fails();
    corrupted.depth = 65;
    fails();
    corrupted = proof;
    corrupted.leaf_index = 9;
    fails();
    corrupted.leaf_index = 0;
    fails();
    corrupted = proof;
    corrupted.leaf_count = 10;
    fails();
    corrupted.leaf_count = 0;
    fails();
    corrupted.leaf_count = std::numeric_limits<std::uint64_t>::max();
    corrupted.depth = 64;
    fails();
    check(!verify_proof(last, proof, empty.root()));
    check(!verify_proof(tree.shards().front(), proof, tree.root()));

    auto record = last;
    const auto changed = [&] {
        check(!verify_proof(record, proof, tree.root()));
        record = last;
    };
    record.shard_id += 'a'; changed();
    record.path_rel += 'a'; changed();
    record.byte_size ^= 1; changed();
    record.record_count ^= 1; changed();
    record.sha256.back() ^= 1; changed();
    record.quality_tier += 'a'; changed();
    record.source_tag += 'a'; changed();
    record.created_utc[18] = '7'; changed();

    // The same concatenated bytes with different field boundaries hash differently.
    auto pair = test::records(1);
    pair[0].quality_tier = "ab";
    pair[0].source_tag = "c";
    const MerkleTree first(pair);
    pair[0].quality_tier = "a";
    pair[0].source_tag = "bc";
    check(first.root() != MerkleTree(pair).root());
}
