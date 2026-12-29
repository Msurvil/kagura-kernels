#include "check.hpp"

#include <algorithm>
#include <random>
#include <vector>

namespace test {

constexpr std::size_t rows = 263;

double check_partitions(std::size_t dim, int scenario, std::mt19937& rng) {
    const auto sample = [&rng]() {
        return static_cast<float>(rng() >> 8) * 0x1p-23f - 1.0f;
    };
    std::vector<float> scores(rows), values(rows * dim);
    for (std::size_t i = 0; i < rows; ++i) {
        const float x = sample();
        switch (scenario) {
            case 0: scores[i] = x * 9; break;
            case 1: scores[i] = 1000 + x; break;
            case 2: scores[i] = -1000 + x * 3; break;
            case 3: scores[i] = i % 5 == 0 ? 1000 + x : -1000 + x; break;
            default: scores[i] = 0;
        }
        if (i % 13 == 0 || (i >= 64 && i < 80)) {
            scores[i] = -std::numeric_limits<float>::infinity();
        }
    }
    for (float& value : values) {
        value = 3 * sample();
    }
    std::vector<double> gold(dim);
    const auto reference = prefill::attention_reference(scores, values, gold);
    CHECK(reference);
    std::vector<float> parts(dim * 64), out(dim);
    double worst = 0;

    for (std::size_t k = 2; k <= 64; ++k) {
        // Sampling with replacement also exercises zero-length pages.
        std::vector<std::size_t> cuts(k + 1);
        cuts.back() = rows;
        for (std::size_t j = 1; j < k; ++j) {
            cuts[j] = scenario == 4 ? rows * j / k : rng() % (rows + 1);
        }
        std::sort(cuts.begin(), cuts.end());
        std::vector<prefill::Split> pairs(k), lses(k);
        for (std::size_t j = 0; j < k; ++j) {
            const auto start = cuts[j];
            const auto count = cuts[j + 1] - start;
            const auto chunk = std::span{parts}.subspan(j * dim, dim);
            const auto result = prefill::attention_chunk(
                std::span{scores}.subspan(start, count),
                std::span{values}.subspan(start * dim, count * dim), chunk);
            CHECK(result);
            pairs[j] = {chunk, result.stats};
            lses[j] = prefill::Split::from_lse(chunk, result.stats.lse());
        }
        if (k % 2 == 1) {
            std::reverse(lses.begin(), lses.end());
        }
        for (const auto backend : test::available_backends()) {
            for (const auto order : test::orders) {
                for (const auto& splits : {std::span{pairs}, std::span{lses}}) {
                    const auto result = prefill::merge(splits, out, order, backend);
                    CHECK(result);
                    CHECK(test::near(result.stats.lse(), reference.stats.lse(), 2e-12));
                    for (std::size_t i = 0; i < dim; ++i) {
                        const double err = std::abs(out[i] - gold[i]);
                        if (!(err <= 1e-6)) {
                            std::fprintf(stderr, "dim=%zu scenario=%d K=%zu lane=%zu error=%.12g\n",
                                         dim, scenario, k, i, err);
                            CHECK(err <= 1e-6);
                        }
                        worst = std::max(worst, err);
                    }
                }
            }
        }
    }
    return worst;
}

} // namespace test

int main() {
    std::mt19937 rng(0x4c534531u);
    double worst = 0;
    for (const auto dim : test::dimensions) {
        for (int scenario = 0; scenario < 5; ++scenario) {
            worst = std::max(worst, test::check_partitions(dim, scenario, rng));
        }
    }
    std::printf("K=2..64, 5 dimensions, 5 score distributions, max_abs_err=%.12g\n", worst);
}
