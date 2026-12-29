#include "check.hpp"

#include <algorithm>
#include <numeric>
#include <random>

using namespace token_pack;

// Scan bins directly and use input order to resolve equal lengths.
static void compare(Packer& p, const std::vector<std::uint32_t>& lengths,
                    std::uint32_t capacity, Algorithm algorithm) {
    p.pack_lengths(lengths, {capacity, algorithm});
    std::vector<std::size_t> order(lengths.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](auto a, auto b) { return lengths[a] > lengths[b]; });
    std::vector<std::vector<std::size_t>> bins;
    std::vector<std::uint32_t> free;
    for (auto index : order) {
        auto chosen = bins.size();
        for (std::size_t b = 0; b < bins.size(); ++b) {
            if (free[b] >= lengths[index] && (chosen == bins.size() || free[b] < free[chosen])) {
                chosen = b;
                if (algorithm == Algorithm::FirstFitDecreasing) break;
            }
        }
        if (chosen == bins.size()) {
            bins.emplace_back();
            free.push_back(capacity);
        }
        bins[chosen].push_back(index);
        free[chosen] -= lengths[index];
    }
    CHECK(p.bin_count() == bins.size());
    for (std::size_t b = 0; b < bins.size(); ++b) {
        const auto actual = p.bin(b);
        CHECK(actual.size() == bins[b].size());
        for (std::size_t j = 0; j < actual.size(); ++j) {
            const auto id = static_cast<std::uint32_t>(bins[b][j]);
            CHECK(actual[j] == Segment{id, 0, lengths[id], lengths[id]});
        }
    }
    const auto sum = std::accumulate(lengths.begin(), lengths.end(), std::uint64_t{0});
    CHECK(p.stats().input_tokens == sum && p.stats().useful_tokens == sum);
}

int main() {
    Packer p;
    std::mt19937 random(82509);
    for (unsigned trial = 0; trial < 500; ++trial) {
        const auto capacity = trial % 2 == 0 ? test::contexts[(trial / 2) % 4] : 1u + trial % 23;
        std::vector<std::uint32_t> lengths(random() % 256);
        for (auto& length : lengths) {
            length = 1 + static_cast<std::uint32_t>(random() % capacity);
        }
        compare(p, lengths, capacity, Algorithm::FirstFitDecreasing);
        compare(p, lengths, capacity, Algorithm::BestFitDecreasing);
    }
}
