#include "tdml/merkle.hpp"
#include "encoding.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <utility>

namespace tdml {
namespace {

using detail::Domain;
using detail::HashWriter;

Digest leaf_hash(const Shard& shard) {
    HashWriter hash(Domain::Leaf);
    hash.text(shard.shard_id);
    hash.text(shard.path_rel);
    hash.number(shard.byte_size);
    hash.number(shard.record_count);
    hash.digest(shard.sha256);
    hash.text(shard.quality_tier);
    hash.text(shard.source_tag);
    hash.text(shard.created_utc);
    return hash.finish();
}

Digest branch_hash(const Digest& left, const Digest& right) {
    HashWriter hash(Domain::Branch);
    hash.digest(left);
    hash.digest(right);
    return hash.finish();
}

Digest root_hash(std::uint64_t count, const Digest& top = {}) {
    HashWriter hash(Domain::Root);
    hash.number(count);
    if (count != 0) hash.digest(top);
    return hash.finish();
}

template<class T>
constexpr T parent_count(T count) noexcept {
    return count / 2 + count % 2;
}

Digest parent_hash(std::span<const Digest> children, std::size_t parent) {
    const auto left = parent * 2;
    return branch_hash(children[left], children[std::min(left + 1, children.size() - 1)]);
}

} // namespace

MerkleTree::MerkleTree(std::span<const Shard> shards) : shards_(shards.begin(), shards.end()) {
    if (shards_.empty()) {
        root_ = root_hash(0);
        return;
    }

    const auto by_id = [](const Shard& a, const Shard& b) { return a.shard_id < b.shard_id; };
    if (!std::is_sorted(shards_.begin(), shards_.end(), by_id)) {
        std::sort(shards_.begin(), shards_.end(), by_id);
    }
    const auto depth = static_cast<std::size_t>(std::bit_width(shards_.size() - 1));
    levels_.reserve(depth + 1);
    auto& leaves = levels_.emplace_back();
    leaves.reserve(shards_.size());
    for (std::size_t i = 0; i < shards_.size(); ++i) {
        if (!valid_shard(shards_[i])) throw std::invalid_argument("Invalid shard record");
        if (i != 0 && shards_[i - 1].shard_id == shards_[i].shard_id) {
            throw std::invalid_argument("Duplicate shard ID");
        }
        leaves.push_back(leaf_hash(shards_[i]));
    }

    while (levels_.back().size() > 1) {
        const auto& children = levels_.back();
        std::vector<Digest> parents;
        const auto count = parent_count(children.size());
        parents.reserve(count);
        for (std::size_t i = 0; i < count; ++i) parents.push_back(parent_hash(children, i));
        levels_.push_back(std::move(parents));
    }
    root_ = root_hash(shards_.size(), levels_.back().front());
}

MerkleProof MerkleTree::proof(std::size_t index) const {
    if (index >= shards_.size()) throw std::out_of_range("Shard index out of range");
    MerkleProof result;
    result.leaf_index = index;
    result.leaf_count = shards_.size();
    for (const auto& level : levels_) {
        if (level.size() == 1) break;
        const auto sibling = index ^ std::size_t{1};
        result.siblings[result.depth++] = level[sibling < level.size() ? sibling : index];
        index /= 2;
    }
    return result;
}

MerkleProof MerkleTree::proof_for(std::string_view shard_id) const {
    const auto pos = std::lower_bound(shards_.begin(), shards_.end(), shard_id,
        [](const Shard& shard, std::string_view id) { return shard.shard_id < id; });
    if (pos == shards_.end() || pos->shard_id != shard_id) {
        throw std::out_of_range("Unknown shard ID");
    }
    return proof(static_cast<std::size_t>(pos - shards_.begin()));
}

bool verify_proof(const Shard& shard, const MerkleProof& proof, const Digest& expected_root) {
    auto width = proof.leaf_count;
    auto index = proof.leaf_index;
    if (index >= width || proof.depth != static_cast<std::size_t>(std::bit_width(width - 1))
        || !valid_shard(shard)) return false;

    auto current = leaf_hash(shard);
    for (std::size_t i = 0; i < proof.depth; ++i) {
        const auto& sibling = proof.siblings[i];
        if ((index ^ 1u) >= width && sibling != current) return false;
        current = (index & 1u) ? branch_hash(sibling, current) : branch_hash(current, sibling);
        index /= 2;
        width = parent_count(width);
    }
    return root_hash(proof.leaf_count, current) == expected_root;
}

bool MerkleTree::verify() const {
    if (shards_.empty()) return levels_.empty() && root_ == root_hash(0);
    if (levels_.empty() || levels_.front().size() != shards_.size()) return false;
    for (std::size_t i = 0; i < shards_.size(); ++i) {
        if (i && shards_[i - 1].shard_id >= shards_[i].shard_id) return false;
        if (!valid_shard(shards_[i]) || levels_.front()[i] != leaf_hash(shards_[i])) return false;
    }
    // Check every cached proof node once, including duplicated odd children.
    for (std::size_t level = 1; level < levels_.size(); ++level) {
        const auto& children = levels_[level - 1];
        const auto& parents = levels_[level];
        if (children.size() <= 1 || parents.size() != parent_count(children.size())) return false;
        for (std::size_t i = 0; i < parents.size(); ++i) {
            if (parents[i] != parent_hash(children, i)) return false;
        }
    }
    return levels_.back().size() == 1 && root_ == root_hash(shards_.size(), levels_.back().front());
}

} // namespace tdml
