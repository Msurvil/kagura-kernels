#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace traj {

struct Fingerprint {
    std::uint64_t hash;
    std::uint64_t simhash;
    std::array<std::uint32_t, 64> minhash;
};

std::uint64_t content_hash(std::string_view bytes);
Fingerprint fingerprint(std::string_view encoded);
double jaccard(const Fingerprint& a, const Fingerprint& b);

struct DedupConfig {
    std::size_t window = 16384;
    unsigned hamming = 2;
    double jaccard = 0.85;
};

enum class Match { distinct, exact, near };

class Deduplicator {
public:
    explicit Deduplicator(DedupConfig config = {});
    Match check_and_insert(const Fingerprint& fp);

private:
    static constexpr std::size_t bands = 20, ways = 4;
    struct Bucket { std::array<std::uint32_t, ways> slots{}; };
    DedupConfig config_;
    std::size_t mask_{}, cursor_{};
    std::vector<Fingerprint> history_;
    std::vector<Bucket> table_;
    // Exact hash buckets use compressed binary tries for colliding keys.
    using Link = std::uint32_t;
    static constexpr Link branch = 1u << 31;
    struct Node { Link children[2]; unsigned bit; };
    std::vector<Link> roots_, free_;
    std::vector<Node> nodes_;
    Link find(std::uint64_t hash) const;
    void erase(std::uint64_t hash);
    void insert(std::uint64_t hash, Link slot);
};

} // namespace traj
