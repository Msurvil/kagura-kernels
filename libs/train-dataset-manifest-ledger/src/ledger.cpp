#include "tdml/ledger.hpp"
#include "encoding.hpp"

#include <limits>
#include <stdexcept>

namespace tdml {
namespace {

Digest manifest_hash(std::uint64_t version, const Digest& previous, const Digest& root) {
    detail::HashWriter hash(detail::Domain::Manifest);
    hash.number(version);
    hash.digest(previous);
    hash.digest(root);
    return hash.finish();
}

bool modified(const Shard& a, const Shard& b) {
    return a.sha256 != b.sha256 || a.byte_size != b.byte_size
        || a.record_count != b.record_count || a.path_rel != b.path_rel
        || a.source_tag != b.source_tag || a.created_utc != b.created_utc;
}

} // namespace

Snapshot::Snapshot(std::uint64_t version, const Digest& previous, std::span<const Shard> shards)
    : version_(version), previous_(previous), tree_(shards),
      manifest_(manifest_hash(version_, previous_, tree_.root())) {}

const Snapshot& ManifestLedger::append(std::span<const Shard> shards) {
    if (size() == std::numeric_limits<std::uint64_t>::max()) {
        throw std::length_error("Manifest version overflow");
    }
    history_.push_back(Snapshot(size() + 1, head_sha256(), shards));
    return history_.back();
}

Digest ManifestLedger::head_sha256() const noexcept {
    return history_.empty() ? Digest{} : history_.back().manifest_sha256();
}

const Snapshot& ManifestLedger::at(std::uint64_t version) const {
    if (version == 0 || version > size()) throw std::out_of_range("Unknown manifest version");
    return history_[static_cast<std::size_t>(version - 1)];
}

const Snapshot* ManifestLedger::find(const Digest& manifest) const noexcept {
    for (const auto& snapshot : history_) {
        if (snapshot.manifest_sha256() == manifest) return &snapshot;
    }
    return nullptr;
}

std::vector<ShardChange> ManifestLedger::diff(std::uint64_t from, std::uint64_t to) const {
    auto a = at(from).shards();
    auto b = at(to).shards();
    std::vector<ShardChange> changes;
    while (!a.empty() || !b.empty()) {
        if (b.empty() || (!a.empty() && a.front().shard_id < b.front().shard_id)) {
            const auto& old = a.front();
            changes.push_back({old.shard_id, ChangeKind::Removed, old.quality_tier, {}});
            a = a.subspan(1);
        } else if (a.empty() || b.front().shard_id < a.front().shard_id) {
            const auto& next = b.front();
            changes.push_back({next.shard_id, ChangeKind::Added, {}, next.quality_tier});
            b = b.subspan(1);
        } else {
            const auto& old = a.front();
            const auto& next = b.front();
            const auto emit = [&](ChangeKind kind) {
                changes.push_back({old.shard_id, kind, old.quality_tier, next.quality_tier});
            };
            if (modified(old, next)) emit(ChangeKind::Modified);
            if (old.quality_tier != next.quality_tier) emit(ChangeKind::TierChanged);
            a = a.subspan(1);
            b = b.subspan(1);
        }
    }
    return changes;
}

bool ManifestLedger::is_ancestor(std::uint64_t earlier, std::uint64_t later) const {
    // A ledger is a single chain with consecutive versions and no forks.
    return at(earlier).version() < at(later).version();
}

std::vector<Digest> ManifestLedger::ancestors(std::uint64_t version) const {
    const auto& snapshot = at(version);
    std::vector<Digest> result;
    result.reserve(static_cast<std::size_t>(snapshot.version() - 1));
    while (version > 1) {
        result.push_back(at(version).prev_manifest_sha256());
        --version;
    }
    return result;
}

bool ManifestLedger::verify() const {
    Digest previous{};
    std::uint64_t version = 0;
    for (const auto& entry : history_) {
        ++version;
        if (entry.version() != version || entry.prev_manifest_sha256() != previous
            || !entry.tree().verify()) return false;
        previous = manifest_hash(version, previous, entry.dataset_merkle_root());
        if (previous != entry.manifest_sha256()) return false;
    }
    return true;
}

bool ManifestLedger::verify(const Digest& expected_head) const {
    return head_sha256() == expected_head && verify();
}

} // namespace tdml
