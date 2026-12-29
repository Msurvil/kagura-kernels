#pragma once

#include "tdml/merkle.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <span>
#include <string>
#include <vector>

namespace tdml {

enum class ChangeKind { Added, Removed, Modified, TierChanged };

struct ShardChange {
    std::string shard_id;
    ChangeKind kind;
    std::string old_tier;
    std::string new_tier;

    bool operator==(const ShardChange&) const = default;
};

class Snapshot {
public:
    [[nodiscard]] std::uint64_t version() const noexcept { return version_; }
    [[nodiscard]] const Digest& prev_manifest_sha256() const noexcept { return previous_; }
    [[nodiscard]] const Digest& dataset_merkle_root() const noexcept { return tree_.root(); }
    [[nodiscard]] const Digest& manifest_sha256() const noexcept { return manifest_; }
    [[nodiscard]] std::span<const Shard> shards() const noexcept { return tree_.shards(); }
    [[nodiscard]] const MerkleTree& tree() const noexcept { return tree_; }

private:
    friend class ManifestLedger;
    Snapshot(std::uint64_t version, const Digest& previous, std::span<const Shard> shards);

    std::uint64_t version_;
    Digest previous_;
    MerkleTree tree_;
    Digest manifest_;
};

class ManifestLedger {
public:
    // Versions start at 1. Appends preserve existing snapshot references.
    const Snapshot& append(std::span<const Shard> shards);
    [[nodiscard]] std::size_t size() const noexcept { return history_.size(); }
    [[nodiscard]] Digest head_sha256() const noexcept;
    [[nodiscard]] const Snapshot& at(std::uint64_t version) const;
    [[nodiscard]] const Snapshot* find(const Digest& manifest) const noexcept;

    [[nodiscard]] std::vector<ShardChange> diff(std::uint64_t from, std::uint64_t to) const;
    [[nodiscard]] bool is_ancestor(std::uint64_t earlier, std::uint64_t later) const;
    [[nodiscard]] std::vector<Digest> ancestors(std::uint64_t version) const;
    [[nodiscard]] bool verify() const;
    [[nodiscard]] bool verify(const Digest& expected_head) const;

private:
    std::deque<Snapshot> history_;
};

} // namespace tdml
