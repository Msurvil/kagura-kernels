// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <cmath>
#include <unordered_map>
#include <unordered_set>

namespace trace_curator {
namespace {
using U64 = std::uint64_t;
constexpr std::size_t bands = 16, probes = 8;

struct DigestHash {
    std::size_t operator()(const Digest& digest) const noexcept {
        std::size_t h = 0;
        for (std::size_t i = 0; i < sizeof h; ++i) h = (h << 8) | digest[i];
        return h;
    }
};

U64 band_key(const Signature& sig, std::size_t i) {
    const auto* p = sig.data() + 4*i;
    const U64 a = (U64(p[0]) << 32) | p[1];
    const U64 b = (U64(p[2]) << 32) | p[3];
    return detail::mix(detail::mix(a) ^ b ^ i);
}

struct Representative {
    Signature signature;
    // One-based links. Each band has a separate chain, newest first.
    std::array<std::size_t, bands> previous;
};
} // namespace

struct Deduplicator::Index {
    ExactHash algorithm;
    unsigned required;
    std::string frame;
    std::unordered_set<U64> fast;
    std::unordered_set<Digest, DigestHash> strong;
    std::unordered_map<U64, std::size_t> heads;
    std::vector<Representative> representatives;

    explicit Index(const Config& config) : algorithm(config.hash),
        required(static_cast<unsigned>(std::ceil(config.similarity * 64))) {}

    bool first_occurrence(const Session& session) {
        frame.clear();
        for (const auto& step : session.steps) {
            frame += static_cast<char>(step.role);
            frame += static_cast<char>(step.failed + 2*step.has_outcome);
            const U64 n = step.text.size();
            for (unsigned i = 0; i < 64; i += 8) frame += static_cast<char>((n >> i) & 255);
            frame += step.text;
        }
        if (algorithm == ExactHash::sha256) return strong.insert(sha256(frame)).second;
        return fast.insert(xxh3(frame)).second;
    }

    bool similar(const Signature& a, const Signature& b) const {
        unsigned same = 0;
        for (std::size_t i = 0; i < a.size(); ++i) same += a[i] == b[i];
        return same >= required;
    }
};

Deduplicator::Deduplicator(const Config& config) {
    config.validate();
    index_ = std::make_unique<Index>(config);
}
Deduplicator::~Deduplicator() = default;

Match Deduplicator::insert(const Session& session, const Signature& signature) {
    auto& idx = *index_;
    if (!idx.first_occurrence(session)) return Match::exact;

    Representative current{signature, {}};
    std::array<U64, bands> keys;
    for (std::size_t i = 0; i < bands; ++i) {
        keys[i] = band_key(signature, i);
        const auto it = idx.heads.find(keys[i]);
        if (it == idx.heads.end()) continue;
        auto link = current.previous[i] = it->second;
        // Cap work even when every document shares a common band.
        for (std::size_t n = 0; link && n < probes; ++n) {
            const auto& candidate = idx.representatives[link-1];
            if (idx.similar(signature, candidate.signature)) return Match::near_duplicate;
            link = candidate.previous[i];
        }
    }
    idx.representatives.push_back(current);
    for (auto key : keys) idx.heads[key] = idx.representatives.size();
    return Match::unique;
}
} // namespace trace_curator
