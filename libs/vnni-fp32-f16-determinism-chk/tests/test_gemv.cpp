#include "test.hpp"

#include <algorithm>
#include <array>
#include <vector>

using namespace parity;

template<class W, class X>
std::vector<float> check(const std::vector<W>& w, const std::vector<X>& x,
                         const std::vector<double>& gold, double tolerance) {
    std::vector<float> y(gold.size()), scratch(gold.size());
    const std::array<std::size_t, 4> counts{1, 2, 3, 12};
    auto report = check_repeatability(y, scratch, counts, 3, [&](auto out, auto count) {
        gemv(w, x, out, {Backend::automatic, count});
    });
    CHECK(report.bit_exact && report.runs == 12);
    for (std::size_t i = 0; i < y.size(); ++i) {
        const auto row = std::span{w}.subspan(i * x.size(), x.size());
        CHECK(test::same_bits(y[i], dot(row, x, Backend::scalar)));
    }
    const auto metrics = evaluate(gold, y, 3);
    CHECK(metrics.finite_pairs == y.size());
    CHECK(metrics.cosine > 0.999);
    CHECK(metrics.l2_relative_error < tolerance);
    return y;
}

template<class Half>
std::vector<Half> encode(const std::vector<float>& a) {
    std::vector<Half> h(a.size());
    std::transform(a.begin(), a.end(), h.begin(), Half::from_float);
    return h;
}

int main() {
    constexpr std::size_t m = 7;
    for (std::size_t k : {1, 31, 32, 33, 257, 8192}) {
        std::vector<float> w(m * k), x(k);
        std::vector<double> gold(m);
        generate(Pattern::normal, 87, w, x);
        gold_gemv(w, x, gold);
        const auto fp32 = check(w, x, gold, 3e-6);
        const auto fp16 = check(encode<Fp16>(w), encode<Fp16>(x), gold, 0.002);
        const auto bf16 = check(encode<Bf16>(w), encode<Bf16>(x), gold, 0.012);
        const auto blocks = blocks_for(k);
        std::vector<WeightBlock> qw(m * blocks);
        std::vector<ActivationBlock> qx(blocks);
        for (std::size_t i = 0; i < m; ++i)
            pack_weights(std::span{w}.subspan(i * k, k), std::span{qw}.subspan(i * blocks, blocks));
        pack_activations(x, qx);
        const auto quantized = check(qw, qx, gold, 0.035);
        for (auto* reference : {&fp32, &fp16, &bf16})
            CHECK(evaluate(*reference, quantized, 3).cosine > 0.999);
    }

    std::array<float, 3> out{1, 2, 3};
    std::span<const float> empty;
    gemv(empty, empty, out, {Backend::automatic, 2});
    for (auto v : out) CHECK(v == 0);
    gemv(empty, out, {});
    CHECK(test::rejects([&] { gemv(empty, empty, out, {Backend::automatic, 0}); }));
    CHECK(test::rejects([&] { gemv(out, out, out); }));
    CHECK(test::rejects([&] { gemv(out, empty, out); }));
    CHECK(test::rejects([&] { gemv(out, std::span{out}.first(2), out); }));
}
