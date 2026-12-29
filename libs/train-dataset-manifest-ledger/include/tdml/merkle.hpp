#pragma once

#include "tdml/sha256.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tdml {

struct Shard {
    std::string shard_id;
    std::string path_rel;
    std::uint64_t byte_size{};
    std::uint64_t record_count{};
    Digest sha256{};
    std::string quality_tier;
    std::string source_tag;
    std::string created_utc;

    bool operator==(const Shard&) const = default;
};

[[nodiscard]] bool valid_shard(const Shard& shard) noexcept;

// Only siblings[0..depth) participate. Direction follows from the index.
struct MerkleProof {
    std::uint64_t leaf_index{};
    std::uint64_t leaf_count{};
    std::size_t depth{};
    std::array<Digest, 64> siblings{};
};

[[nodiscard]] bool verify_proof(const Shard& shard, const MerkleProof& proof,
                                const Digest& expected_root);

class MerkleTree {
public:
    explicit MerkleTree(std::span<const Shard> shards);

    [[nodiscard]] std::span<const Shard> shards() const noexcept { return shards_; }
    [[nodiscard]] const Digest& root() const noexcept { return root_; }
    [[nodiscard]] MerkleProof proof(std::size_t index) const;
    [[nodiscard]] MerkleProof proof_for(std::string_view shard_id) const;
    [[nodiscard]] bool verify() const;

private:
    std::vector<Shard> shards_;
    std::vector<std::vector<Digest>> levels_;
    Digest root_{};
};

} // namespace tdml
