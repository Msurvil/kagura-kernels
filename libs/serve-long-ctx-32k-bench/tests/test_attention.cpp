#include "check.hpp"
#include "longctx/attention.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

using namespace longctx;

int main() {
    constexpr std::size_t dim = 3, n = 139;
    ElasticKvArena arena(dim, 2);
    arena.create(1);
    std::vector<float> keys(n * dim), values(keys.size());
    for (std::size_t i = 0; i < keys.size(); ++i) {
        keys[i] = std::sin(float(i));
        values[i] = std::cos(float(i) / 3);
    }
    const std::array<float, dim> query{1, 2, -3};
    std::array<float, dim> output{};
    AttentionWorkspace work(n);
    CHECK(work.dense(arena.read(1), query, output).empty());
    arena.resize(1, n);
    arena.write(1, 0, keys, values);
    const BlockId all[]{0, 1, 2}, subset[]{2, 0};
    {
        auto view = arena.read(1);
        auto verify = [&](std::span<const BlockId> ids, std::span<const float> masses) {
            std::array<double, dim> expected{};
            std::vector<double> reference(ids.size());
            double total = 0;
            for (std::size_t b = 0; b < ids.size(); ++b) {
                const std::size_t begin = ids[b] * 64;
                for (auto t = begin; t < std::min(begin + 64, n); ++t) {
                    double score = 0;
                    for (std::size_t d = 0; d < dim; ++d) score += double(query[d]) * keys[t * dim + d];
                    const double weight = std::exp(score / std::sqrt(double(dim)));
                    reference[b] += weight;
                    total += weight;
                    for (std::size_t d = 0; d < dim; ++d) expected[d] += values[t * dim + d] * weight;
                }
            }
            CHECK(masses.size() == ids.size());
            for (std::size_t i = 0; i < masses.size(); ++i) {
                CHECK(std::abs(masses[i] - reference[i] / total) < 2e-6);
            }
            for (std::size_t d = 0; d < dim; ++d) CHECK(std::abs(output[d] - expected[d] / total) < 2e-6);
        };
        verify(all, work.dense(view, query, output));
        const auto dense_output = output;
        verify(all, work.sparse(view, query, all, output));
        CHECK(output == dense_output);
        verify(subset, work.sparse(view, query, subset, output, Backend::scalar));
        CHECK(work.sparse(view, query, {}, output).empty());
        CHECK((output == std::array<float, dim>{}));
        const BlockId invalid[]{3}, duplicate[]{1, 1};
        CHECK(throws<std::out_of_range>([&] { work.sparse(view, query, invalid, output); }));
        CHECK(throws<std::invalid_argument>([&] { work.sparse(view, query, duplicate, output); }));
        CHECK(throws<std::invalid_argument>([&] { work.dense(view, query, {}); }));
        CHECK(throws<std::length_error>([&] { AttentionWorkspace(n - 1).dense(view, query, output); }));
    }
    const float large[]{10000, 0, 0};
    arena.write(1, n - 1, large, query);
    const auto mass = work.dense(arena.read(1), query, output);
    CHECK(mass.back() == 1 && mass.front() == 0 && output == query);

    // A single high logit gives the middle block the most probability
    // despite its low mean. The expected recall at budget two is 1/2.
    std::fill(keys.begin(), keys.end(), 0.f);
    for (std::size_t t = 0; t < 64; ++t) keys[t * dim] = 2;
    keys[64 * dim] = 12;
    for (std::size_t t = 128; t < n; ++t) keys[t * dim] = 1;
    const float axis[]{1, 0, 0};
    SparseBlockIndex index(dim, n);
    QueryWorkspace selection(3), oracle(3);
    arena.resize(1, 0);
    for (std::size_t t = 0; t < n; ++t) {
        const std::span<const float> row(keys.data() + t * dim, dim);
        arena.resize(1, t + 1);
        arena.write(1, t, row, row);
        index.append(row);
    }
    const auto predicted = index.select(axis, 2, selection);
    const auto truth = oracle.rank(work.dense(arena.read(1), axis, output), 2);
    CHECK(predicted[0] == 0 && predicted[1] == 2);
    CHECK(truth[0] == 1 && truth[1] == 0);
}
