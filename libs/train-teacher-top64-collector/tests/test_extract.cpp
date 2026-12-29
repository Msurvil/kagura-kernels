#include "support.hpp"

#include <numeric>

namespace {

void reference(std::span<const float> scores, bool weights) {
    const auto top = weights ? tk64::extract_probabilities(scores) : tk64::extract_top64(scores);
    std::vector<std::uint32_t> ids(scores.size());
    std::iota(ids.begin(), ids.end(), 0u);
    std::stable_sort(ids.begin(), ids.end(),
                     [&](auto i, auto j) { return scores[i] > scores[j]; });
    CHECK(top.vocab_size == scores.size());
    for (std::size_t i = 0; i < tk64::k; ++i) {
        CHECK(top.ids[i] == ids[i]);
        const float x = scores[ids[i]];
        CHECK(top.logits[i] == (weights ? float(std::log(double(x))) : x));
    }

    const long double shift = weights ? 0 : scores[ids.front()];
    auto mass = [&](std::size_t i) -> long double {
        const long double x = scores[ids[i]];
        return weights ? x : std::exp(x - shift);
    };
    long double total = 0, correction = 0;
    auto add = [&](long double v) {
        const auto next = total + v;
        correction += total >= v ? (total - next) + v : (v - next) + total;
        total = next;
    };
    for (std::size_t i = ids.size(); i-- > tk64::k;) add(mass(i));
    const auto tail = total + correction;
    for (std::size_t i = tk64::k; i-- > 0;) add(mass(i));
    total += correction;
    CHECK(std::abs(top.p_tail - tail / total) < 3e-14L);
    const long double expected = shift + std::log(total);
    const double nearest = static_cast<double>(expected);
    const double ulp = std::nextafter(nearest, std::numeric_limits<double>::infinity()) - nearest;
    CHECK(std::abs(top.logsumexp - nearest) <= ulp + 3e-14);
    const auto p = top.probabilities();
    const auto log_p = top.log_probabilities();
    CHECK(std::abs(std::accumulate(p.begin(), p.end(), top.p_tail) - 1) < 1e-14);
    for (std::size_t i = 0; i < tk64::k; ++i) {
        CHECK(std::abs(p[i] - std::exp(log_p[i])) < 2e-15);
        CHECK(std::abs(p[i] - mass(i) / total) < (weights ? 1e-7L : 2e-14L));
    }
}

} // namespace

int main() {
    test::Random rng;
    for (auto n : {64, 65, 71, 72, 1234, 32768, 131072, 152000, 155648}) {
        std::vector<float> row(n);
        for (auto& x : row) x = rng.score() * 8;
        reference(row, false);
        for (auto& x : row) x = static_cast<float>(rng.next() % 10000);
        reference(row, true);
        for (auto& x : row) x = static_cast<float>(rng.next() % 19) - 5000;
        reference(row, false);
    }
}
