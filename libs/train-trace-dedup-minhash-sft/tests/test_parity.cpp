#include "check.hpp"
#include "trace_dedup/splitter.hpp"

#include <bit>
#include <cmath>
#include <string>

using namespace trace_dedup;

namespace {

std::string words(std::uint64_t mask) {
    std::string text;
    for (unsigned i = 0; i < 64; ++i) {
        if (mask & (std::uint64_t{1} << i)) text += "word" + std::to_string(i) + " ";
    }
    return text;
}

void compare_pairs() {
    std::vector<std::uint64_t> masks{0};
    for (unsigned length = 2; length <= 32; length += 2) {
        for (unsigned offset = 0; offset < 10; ++offset) {
            masks.push_back(((std::uint64_t{1} << length) - 1) << offset);
        }
    }
    const auto n = masks.size();
    std::vector<std::string> texts(n), ids(n);
    std::vector<Trace> input;
    for (std::size_t i = 0; i < n; ++i) {
        texts[i] = words(masks[i]);
        ids[i] = std::to_string(i);
        input.push_back({ids[i], texts[i], static_cast<double>(i)});
    }

    Config config;
    config.shingling.k = 1;
    for (double t : {0.001, 0.4, 2.0 / 3, 0.8, std::nextafter(0.8, 1.0), 1.0}) {
        config.threshold = t;
        for (auto bands : {1U, 32U}) {
            config.bands = bands;
            config.rows = num_hashes / bands;
            std::vector<double> scores(n * n, -1);
            const auto result = ClusterSplitter(config).split(input, [&](const Match& match) {
                const auto index = match.left * n + match.right;
                CHECK(scores[index] < 0);
                scores[index] = scores[match.right * n + match.left] = match.similarity;
            });
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = i + 1; j < n; ++j) {
                    const double exact = static_cast<double>(std::popcount(masks[i] & masks[j])) /
                                         std::popcount(masks[i] | masks[j]);
                    CHECK(scores[i * n + j] == (exact >= t ? exact : -1));
                    if (exact >= t) {
                        CHECK(result.detection.cluster_of[i] == result.detection.cluster_of[j]);
                        CHECK(result.partition[i] == result.partition[j]);
                    }
                }
            }
        }
    }
}

void shared_boilerplate() {
    constexpr std::size_t count = 256;
    std::vector<std::string> texts(count), ids(count);
    std::vector<Trace> input;
    for (std::size_t i = 0; i < count; ++i) {
        ids[i] = std::to_string(i);
        texts[i] = words(0xffff);
        for (unsigned j = 0; j < 64; ++j) {
            texts[i] += " local_" + ids[i] + "_" + std::to_string(j);
        }
        input.push_back({ids[i], texts[i]});
    }
    Config config;
    config.shingling.k = 1;
    const auto stats = Deduplicator(config).detect(input).stats;
    CHECK(stats.clusters == count);
    std::printf("Shared boilerplate candidates: %zu LSH, %zu prefix out of %zu pairs\n",
                stats.lsh_candidates, stats.prefix_candidates, count * (count - 1) / 2);
    CHECK(stats.prefix_candidates < count * 2);
}

} // namespace

int main() {
    compare_pairs();
    shared_boilerplate();
}
