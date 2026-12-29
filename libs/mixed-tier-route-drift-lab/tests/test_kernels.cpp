#include "check.hpp"
#include "route_drift/metrics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

using namespace route_drift;
using namespace test;

namespace {

void verify_selection(std::span<const float> row, const Route& selected, double margin) {
    std::vector<Expert> order(row.size());
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](Expert i, Expert j) { return row[i] > row[j]; });
    const auto k = selected.size();
    check(std::ranges::equal(selected.ids(), std::span{order}.first(k)));
    near(margin, static_cast<double>(row[order[k - 1]]) - row[order[k]], 0.0);
    near(selected.margin(), margin, 0.0);
    double sum = 0.0;
    for (const auto id : selected.ids()) {
        sum += std::exp(static_cast<double>(row[id]));
    }
    for (std::size_t i = 0; i < k; ++i) {
        near(selected.weights()[i], std::exp(static_cast<double>(row[order[i]])) / sum);
    }
}

void verify_overlap(const Route& a, const Route& b, double jaccard, const Metrics& m) {
    const auto k = a.size();
    constexpr double p = 0.83;
    double rbo = 0.0;
    double power = 1.0;
    std::size_t common = 0;
    for (std::size_t depth = 1; depth <= k; ++depth) {
        common = 0;
        for (auto id : a.ids().first(depth)) {
            common += static_cast<std::size_t>(std::ranges::count(b.ids().first(depth), id));
        }
        const auto fraction = static_cast<double>(common) / static_cast<double>(depth);
        rbo += (1.0 - p) * power * fraction;
        power *= p;
        if (depth == k) {
            rbo += power * fraction;
        }
    }
    near(m.rbo, rbo);
    near(m.recall, static_cast<double>(common) / static_cast<double>(k));
    near(jaccard, static_cast<double>(common) / static_cast<double>(2 * k - common), 0.0);
    near(m.jaccard, jaccard, 0.0);
}

void verify_gates(const Route& a, const Route& b, std::size_t experts, const Metrics& m) {
    std::vector<double> x(experts), y(experts);
    for (std::size_t i = 0; i < a.size(); ++i) {
        x[a.ids()[i]] = a.weights()[i];
        y[b.ids()[i]] = b.weights()[i];
    }
    double minimum = 0.0, maximum = 0.0, l1 = 0.0;
    for (std::size_t id = 0; id < experts; ++id) {
        minimum += std::min(x[id], y[id]);
        maximum += std::max(x[id], y[id]);
        l1 += std::abs(x[id] - y[id]);
    }
    const auto xx = std::inner_product(x.begin(), x.end(), x.begin(), 0.0);
    const auto yy = std::inner_product(y.begin(), y.end(), y.begin(), 0.0);
    const auto xy = std::inner_product(x.begin(), x.end(), y.begin(), 0.0);
    near(m.weighted_jaccard, minimum / maximum);
    near(m.gate_l1, l1);
    near(m.cosine_distance, 1.0 - xy / (std::sqrt(xx) * std::sqrt(yy)));
}

void exercise(std::size_t k, std::size_t experts, Backend backend, std::minstd_rand& random) {
    constexpr std::size_t rows = 7;
    std::vector<float> data(2 * rows * experts + 1);
    auto logits = std::span{data}.subspan(1); // deliberately unaligned
    for (auto& score : logits) {
        score = static_cast<float>(static_cast<int>(random() % 25) - 12) / 4.0f;
    }
    std::ranges::fill(logits.first(experts), -1.0f);
    std::ranges::fill(logits.last(experts), 0.0f);

    std::array<Route, 2 * rows> expected, actual;
    std::array<double, 2 * rows> margins{};
    select_routes(logits, experts, k, expected, Backend::scalar);
    select_routes(logits, experts, k, actual, backend);
    batch_margins(logits, experts, k, margins, backend);
    for (std::size_t i = 0; i < actual.size(); ++i) {
        check(actual[i].size() == k);
        check(std::ranges::equal(actual[i].weights(), expected[i].weights()));
        check(std::ranges::equal(actual[i].ids(), expected[i].ids()));
        near(expected[i].margin(), margins[i], 0.0);
        verify_selection(logits.subspan(i * experts, experts), actual[i], margins[i]);
    }

    std::array<double, rows> result{}, reference{};
    auto a = std::span{actual}.first(rows);
    auto b = std::span{actual}.last(rows);
    batch_jaccard(a, b, result, backend);
    batch_jaccard(a, b, reference, Backend::scalar);
    check(result == reference);
    for (std::size_t i = 0; i < rows; ++i) {
        const auto m = compare(a[i], b[i], 0.83, backend);
        check(m == compare(a[i], b[i], 0.83, Backend::scalar));
        verify_overlap(a[i], b[i], result[i], m);
        verify_gates(a[i], b[i], experts, m);
    }
}

} // namespace

int main() {
    const auto backend = avx2_available() ? Backend::avx2 : Backend::scalar;
    check(resolve_backend(Backend::automatic) == backend);
    if (!avx2_available()) {
        rejects([] { (void)resolve_backend(Backend::avx2); });
    }
    std::minstd_rand random(19287);
    for (std::size_t k = 1; k <= max_k; ++k) {
        exercise(k, k + 1, backend, random);
        exercise(k, 65 + k % 8, backend, random);
        exercise(k, 128, backend, random);
    }
}
