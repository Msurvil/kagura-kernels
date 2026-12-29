#include "tdml/ledger.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::size_t count = 12'001;
constexpr std::size_t rounds = 5;
constexpr std::size_t diffs_per_round = 30;

struct Samples {
    std::array<double, rounds> seconds{};

    void record(std::size_t round, Clock::time_point start) {
        seconds[round] = std::chrono::duration<double>(Clock::now() - start).count();
    }

    double median() const {
        auto times = seconds;
        std::sort(times.begin(), times.end());
        return times[rounds / 2];
    }
};

tdml::Shard make_shard(std::size_t index) {
    const auto key = std::to_string(1'000'000 + index);
    return {"shard-" + key, "train/" + key + ".bin", 1'000'000 + 33 * index,
            3000 + index % 500, tdml::sha256(key), "approved", "corpus-04", "2026-01-01T00:00:00Z"};
}

void require(bool valid) {
    if (!valid) throw std::runtime_error("Benchmark correctness check failed");
}

} // namespace

int main() {
    std::vector<tdml::Shard> input;
    input.reserve(count);
    for (std::size_t i = 0; i < count; ++i) input.push_back(make_shard(i * 4096 % count));
    auto next = input;
    std::size_t changes = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (i % 20 == 0) {
            next[i].quality_tier = "review";
            ++changes;
        } else if (i % 20 == 1) {
            ++next[i].byte_size;
            next[i].sha256 = tdml::sha256(next[i].path_rel);
            ++changes;
        } else if (i % 20 == 2) {
            next[i] = make_shard(i + count);
            changes += 2;
        }
    }

    std::vector<tdml::MerkleProof> proofs(count);
    Samples build, diff, generate, verify, audit;
    tdml::Digest head{};
    for (std::size_t round = 0; round < rounds; ++round) {
        tdml::ManifestLedger ledger;
        auto start = Clock::now();
        ledger.append(input);
        const auto& snapshot = ledger.append(next);
        build.record(round, start);
        if (round != 0) require(head == ledger.head_sha256());
        head = ledger.head_sha256();

        start = Clock::now();
        for (std::size_t i = 0; i < diffs_per_round; ++i) {
            require(ledger.diff(1, 2).size() == changes);
        }
        diff.record(round, start);

        start = Clock::now();
        for (std::size_t i = 0; i < count; ++i) proofs[i] = snapshot.tree().proof(i);
        generate.record(round, start);

        start = Clock::now();
        for (std::size_t i = 0; i < count; ++i) {
            require(tdml::verify_proof(snapshot.shards()[i], proofs[i], snapshot.dataset_merkle_root()));
        }
        verify.record(round, start);

        start = Clock::now();
        require(ledger.verify(head));
        audit.record(round, start);
    }

    std::cout << "Median of " << rounds << " rounds, " << count << " shards per snapshot, "
              << changes << " changes per diff\n"
              << "Head " << tdml::to_hex(head) << '\n'
              << std::fixed << std::setprecision(2)
              << "Build           " << 2 / build.median() << " snapshots/s, "
              << 2 * count / build.median() << " shards/s\n"
              << "Diff            " << diffs_per_round / diff.median() << " diffs/s, "
              << count * diffs_per_round / diff.median() << " shard pairs/s\n"
              << "Generate proof  " << count / generate.median() << " ops/s\n"
              << "Verify proof    " << count / verify.median() << " ops/s, "
              << std::setprecision(3) << 1e6 * verify.median() / count << " us/proof\n"
              << "Audit chain     " << 2 * count / audit.median() << " shards/s\n";
}
