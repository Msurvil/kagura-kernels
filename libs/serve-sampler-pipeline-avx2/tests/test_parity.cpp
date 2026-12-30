#include "check.hpp"

#include <algorithm>
#include <numeric>
#include <random>

using namespace serve_sampler;

namespace {

// Independent dense reference. Sort every eligible ID and apply both
// probability filters to normalized masses in extended precision.
std::vector<Candidate> reference(std::vector<float> logits, const Parameters& p,
                                 std::span<const TokenId> history) {
    std::vector<unsigned> count(logits.size());
    for (auto id : history.last(std::min(history.size(), p.history_window))) {
        ++count[id];
    }
    std::vector<TokenId> ids;
    for (TokenId i = 0; i < logits.size(); ++i) {
        if (logits[i] == test::masked) {
            continue;
        }
        if (count[i]) {
            const double x = logits[i];
            const double repeated = x < 0 ? x * p.repetition_penalty : x / p.repetition_penalty;
            logits[i] = static_cast<float>(repeated - count[i] * double(p.frequency_penalty)
                                          - p.presence_penalty);
        }
        ids.push_back(i);
    }
    std::sort(ids.begin(), ids.end(), [&](TokenId a, TokenId b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });
    if (p.temperature == 0) {
        return {{ids.front(), 1}};
    }
    if (p.top_k && p.top_k < ids.size()) {
        ids.resize(p.top_k);
    }
    std::vector<long double> mass;
    for (auto id : ids) {
        const auto diff = static_cast<long double>(logits[id]) - logits[ids.front()];
        mass.push_back(std::exp(diff / p.temperature));
    }
    auto sum_ld = [](const std::vector<long double>& v) {
        long double sum = 0.0L, c = 0.0L;
        for (auto x : v) {
            const long double t = sum + x;
            c += std::abs(sum) >= std::abs(x) ? (sum - t) + x : (x - t) + sum;
            sum = t;
        }
        return sum + c;
    };
    const auto total = sum_ld(mass);
    for (auto& w : mass) {
        w /= total;
    }
    while (mass.back() < p.min_p * mass.front()) {
        mass.pop_back();
    }
    const auto filtered = sum_ld(mass);
    std::size_t n = 0;
    long double prefix = 0.0L, pc = 0.0L;
    do {
        const long double x = mass[n++];
        const long double t = prefix + x;
        pc += std::abs(prefix) >= std::abs(x) ? (prefix - t) + x : (x - t) + prefix;
        prefix = t;
    } while (n < mass.size() && (p.top_p == 1 || (prefix + pc) / filtered < p.top_p));
    prefix += pc;
    std::vector<Candidate> expected;
    for (std::size_t i = 0; i < n; ++i) {
        expected.push_back({ids[i], static_cast<double>(mass[i] / prefix)});
    }
    if ((p.top_k == 0 || p.top_k >= logits.size()) && p.top_p == 1) {
        std::sort(expected.begin(), expected.end(), [](Candidate a, Candidate b) {
            return a.id < b.id;
        });
    }
    return expected;
}

} // namespace

int main() {
    SamplerPipeline scalar(152064, Backend::scalar);
    SamplerPipeline exact(152064);
    SamplerPipeline fast(152064, Backend::automatic, Math::fast);
    std::mt19937 rng(107);
    std::vector<std::size_t> sizes{32768, 131072, 152064, 32771, 1019, 255, 128};
    for (std::size_t n = 1; n <= 96; ++n) {
        sizes.push_back(n);
    }
    for (auto n : sizes) {
        std::vector<float> scores(n);
        std::vector<TokenId> history(175);
        for (auto& x : scores) {
            x = rng() % 13 == 0 ? test::masked : (static_cast<int>(rng() % 277) - 130) / 24.0f;
        }
        scores.back() = 0;
        for (auto& id : history) {
            id = static_cast<TokenId>(rng() % n);
        }
        for (std::size_t round = 0; round < 8; ++round) {
            Parameters p;
            p.repetition_penalty = 1.23f;
            p.frequency_penalty = 0.0625f;
            p.presence_penalty = 0.43f;
            p.history_window = rng() % 192;
            p.temperature = round == 0 ? 0.0f : 0.28f + 0.17f * round;
            constexpr std::size_t k[]{0, 1, 2, 17, 64, 0, 0, 137};
            p.top_k = k[round];
            p.top_p = round % 3 == 0 ? 1.0 : 0.918273;
            p.min_p = round % 2 == 0 ? 0.0 : 0.027;
            const auto seed = rng();
            const auto expected = ::reference(scores, p, history);
            const auto gold = scalar.sample(scores, p, seed, history);
            test::simplex(scalar.distribution(), gold, n);
            CHECK(scalar.distribution().size() == expected.size());
            for (std::size_t i = 0; i < expected.size(); ++i) {
                const auto c = scalar.distribution()[i];
                CHECK(c.id == expected[i].id);
                CHECK(std::abs(c.probability - expected[i].probability) <
                      2e-14 * expected[i].probability);
            }
            const auto match = exact.sample(scores, p, seed, history);
            CHECK(match.token == gold.token);
            test::identical(exact.distribution(), scalar.distribution());
            const auto approximate = fast.sample(scores, p, seed, history);
            CHECK(approximate.token == gold.token);
            test::simplex(fast.distribution(), approximate, n);
            CHECK(fast.distribution().size() == expected.size());
            for (std::size_t i = 0; i < expected.size(); ++i) {
                const auto c = fast.distribution()[i];
                const auto g = scalar.distribution()[i];
                CHECK(c.id == g.id);
                CHECK(std::abs(c.probability - g.probability) <= 1e-15 * g.probability);
            }
        }
    }
}
