// SPDX-License-Identifier: MIT
#include "topp_radix_select.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <vector>

namespace {
using namespace topp_radix_select;
constexpr float inf = std::numeric_limits<float>::infinity();
constexpr float nan_value = std::numeric_limits<float>::quiet_NaN();
constexpr float tiny = std::numeric_limits<float>::denorm_min();
constexpr float big = std::numeric_limits<float>::max();

[[noreturn]] void fail(const char* check, int line) {
    std::cerr << "check failed at line " << line << " (" << check << ")\n";
    std::exit(1);
}
#define CHECK(expr) do { if (!(expr)) fail(#expr, __LINE__); } while (false)

bool same(token a, token b) {
    return a.token_id == b.token_id &&
           std::bit_cast<std::uint32_t>(a.value) == std::bit_cast<std::uint32_t>(b.value);
}

// Compare using floating-point relations only, independent of the radix key.
bool greater_logit(token a, token b) {
    if (std::isnan(a.value)) {
        return false;
    }
    if (std::isnan(b.value)) {
        return true;
    }
    if (a.value == b.value) {
        return !std::signbit(a.value) && std::signbit(b.value);
    }
    return a.value > b.value;
}

struct oracle {
    std::vector<token> ordered;
    std::vector<double> cumulative;

    explicit oracle(std::span<const float> xs) {
        for (std::uint32_t i = 0; i < xs.size(); ++i) {
            ordered.push_back({i, xs[i]});
        }
        std::stable_sort(ordered.begin(), ordered.end(), greater_logit);
        if (ordered.empty()) {
            return;
        }
        const double maximum = ordered.front().value;
        double sum = 0;
        double correction = 0;
        for (const auto t : ordered) {
            if (std::isnan(t.value) || t.value == -inf || (maximum == inf && t.value != inf)) {
                break;
            }
            const double w = maximum == inf ? 1 : std::exp(static_cast<double>(t.value) - maximum);
            // Descending nonnegative weights allow compensated addition.
            const double next = sum + w;
            correction += (sum - next) + w;
            sum = next;
            cumulative.push_back(sum + correction);
        }
    }

    std::size_t nucleus(double p) const {
        if (!(p > 0) || cumulative.empty()) {
            return 0;
        }
        if (p >= 1) {
            return cumulative.size();
        }
        const double target = p * cumulative.back();
        const auto it = std::lower_bound(cumulative.begin(), cumulative.end(), target);
        return static_cast<std::size_t>(it - cumulative.begin()) + 1;
    }
};

void verify(std::span<const float> xs, const oracle& ref, std::size_t n,
            cutoff result, std::span<const token> out) {
    CHECK(result.count == n);
    if (n) {
        CHECK(same(result.last, ref.ordered[n - 1]));
    }
    // Check every membership decision and the entire materialized set.
    std::vector<bool> expected(xs.size());
    for (std::size_t j = 0; j < n; ++j) {
        expected[ref.ordered[j].token_id] = true;
    }
    std::size_t written = 0;
    for (std::uint32_t i = 0; i < xs.size(); ++i) {
        CHECK(result.contains(i, xs[i]) == expected[i]);
        if (expected[i]) {
            CHECK(same(out[written++], token{i, xs[i]}));
        }
    }
    CHECK(written == n);
}

template<unsigned Bits>
void verify_k(std::span<const float> xs, const oracle& ref, std::size_t k) {
    std::vector<token> output(k, {UINT32_MAX, 0});
    const auto result = radix_select_topk<Bits>(xs, output);
    const auto n = std::min(k, xs.size());
    verify(xs, ref, n, result, output);
    if (n < k) {
        CHECK(output[n].token_id == UINT32_MAX);
    }
}

void verify_p(std::span<const float> xs, const oracle& ref, double p) {
    const auto n = ref.nucleus(p);
    const auto result = radix_select_topp(xs, p);
    std::vector<token> output(n);
    CHECK(copy_selected(xs, result, output) == n);
    verify(xs, ref, n, result, output);
}

void parity(std::span<const float> xs) {
    const oracle ref(xs);
    for (auto k : {0u, 1u, 5u, 40u, 100u, 1024u, static_cast<unsigned>(xs.size())}) {
        verify_k<8>(xs, ref, k);
        verify_k<11>(xs, ref, k);
    }
    for (double p : {0.01, 0.5, 0.9, 0.95, 1.0}) {
        verify_p(xs, ref, p);
    }
}

void test_size(unsigned n) {
    std::mt19937 rng(71 + n);
    std::normal_distribution<float> normal(0, 2);
    std::vector<float> xs(n);
    for (auto& x : xs) {
        x = normal(rng);
    }
    parity(xs);
    for (auto& x : xs) {
        x = static_cast<float>(rng() % 9) - 6;
    }
    parity(xs);
    const std::array special{-inf, nan_value, -tiny, -0.f, 0.f, tiny, -1.f, -1000.f,
                             -big, -nan_value, 1.f, std::nextafter(1.f, 0.f)};
    for (auto& x : xs) {
        x = special[rng() % special.size()];
    }
    parity(xs);
    for (std::size_t i = 0; i < xs.size(); i += 3) {
        xs[i] = inf;
    }
    parity(xs);
    std::fill(xs.begin(), xs.end(), -3.f);
    parity(xs);
}

void test_keys() {
    static_assert(float_to_sortable_u32(-0.f) == 0x7fffffffu);
    static_assert(float_to_sortable_u32(+0.f) == 0x80000000u);
    static_assert(float_to_sortable_u32(-inf) == 0x007fffffu);
    static_assert(float_to_sortable_u32(inf) == 0xff800000u);
    const std::array ordered{-inf, -big, -1.f, -tiny, -0.f, +0.f, tiny, 1.f, big, inf};
    for (std::size_t i = 1; i < ordered.size(); ++i) {
        CHECK(float_to_sortable_u32(ordered[i - 1]) < float_to_sortable_u32(ordered[i]));
    }
    std::mt19937 rng(79);
    for (unsigned i = 0; i < 100000; ++i) {
        const auto bits = static_cast<std::uint32_t>(rng());
        const auto key = float_to_sortable_u32(std::bit_cast<float>(bits));
        CHECK(((key >> 31) ? (key ^ 0x80000000u) : ~key) == bits);
    }
}

void test_mass() {
    // All exponent positions, including subnormals and limb boundaries.
    for (int e = -1074; e <= 0; ++e) {
        const double x = std::ldexp(1.0, e);
        const double y = std::nextafter(x, 0.0);
        detail::weight_sum sum;
        sum.add(x);
        sum.add(y);
        CHECK(sum.rounded() == x + y);
        const auto copy = sum;
        sum.merge(copy);
        CHECK(sum.rounded() == 2 * x + 2 * y);
    }
    detail::weight_sum sum;
    sum.add(1);
    sum.add(std::ldexp(1.0, -53));
    CHECK(sum.rounded() == 1);
    sum.add(std::numeric_limits<double>::denorm_min());
    CHECK(sum.rounded() == std::nextafter(1., 2.));

    // Propagate a carry through all lower words of the accumulator.
    detail::weight_sum chain;
    for (int e = -1074; e < 0; ++e) {
        chain.add(std::ldexp(1.0, e));
    }
    chain.add(std::numeric_limits<double>::denorm_min());
    CHECK(chain.rounded() == 1);
    for (int i = 0; i < 31; ++i) {
        const auto copy = chain;
        chain.merge(copy);
    }
    CHECK(chain.rounded() == 2147483648.);
}

void boundaries(std::span<const float> xs) {
    const oracle ref(xs);
    for (const auto prefix : ref.cumulative) {
        const auto p = prefix / ref.cumulative.back();
        verify_p(xs, ref, std::nextafter(p, 0.0));
        verify_p(xs, ref, p);
        verify_p(xs, ref, std::nextafter(p, 1.0));
    }
}

void edges() {
    test_keys();
    test_mass();
    parity({});
    parity(std::array{nan_value, -nan_value, -inf, -inf});
    parity(std::array{big, -big, -tiny, 0.f, -inf, nan_value, big});
    parity(std::array{-0.f, 0.f, -0.f, 0.f, tiny, -tiny});
    parity(std::array{std::bit_cast<float>(0x7f800001u), 1.f, -inf, -nan_value});
    boundaries(std::array{-33.f, -32.f, -34.f, -33.f, 0.f, -1000.f, -35.f});
    boundaries(std::array{-0.f, 0.f, -tiny, tiny, 0.125f, -0.125f, 0.01f, -0.01f});
    boundaries(std::array{inf, nan_value, 4.f, inf, -inf, inf});
    std::array<float, 97> cluster{};
    for (std::size_t i = 0; i < cluster.size(); ++i) {
        cluster[i] = 1.f + static_cast<float>(i % 29) * std::numeric_limits<float>::epsilon();
    }
    boundaries(cluster);
    const std::array equal{1.f, 1.f, 1.f, 1.f};
    const oracle ref(equal);
    for (double p : {-1., 0., std::nextafter(0., 1.), std::nextafter(.5, 0.), .5,
                     std::nextafter(.5, 1.), std::nextafter(1., 0.), 1., 2.,
                     std::numeric_limits<double>::quiet_NaN()}) {
        verify_p(equal, ref, p);
    }
    std::array<token, 1> buffer{token{99, 42.f}};
    CHECK(copy_selected(equal, radix_select_topk(equal, 2), buffer) == 0);
    CHECK(same(buffer.front(), token{99, 42.f}));

    // Exercise every rank on small inputs with arbitrary binary32 patterns.
    std::mt19937 rng(42);
    for (unsigned trial = 0; trial < 80; ++trial) {
        std::array<float, 37> xs{};
        for (float& x : xs) {
            x = std::bit_cast<float>(static_cast<std::uint32_t>(rng()));
        }
        const oracle sorted(xs);
        for (unsigned k = 1; k <= xs.size(); ++k) {
            verify_k<8>(xs, sorted, k);
            verify_k<11>(xs, sorted, k);
            verify_p(xs, sorted, static_cast<double>(k) / xs.size());
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        edges();
    } else {
        test_size(static_cast<unsigned>(std::strtoul(argv[1], nullptr, 10)));
    }
}
