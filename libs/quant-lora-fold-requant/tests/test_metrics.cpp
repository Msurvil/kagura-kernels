#include "support.hpp"

namespace {
bool close_to(double actual, double expected) {
    return std::abs(actual - expected) < 1e-11;
}
} // namespace

int main() {
    constexpr auto src = qlfr::Format::mxfp8;
    constexpr auto dst = qlfr::Format::mxfp4;
    const auto values = test::random_values(5 * 47, 911);
    const auto data = test::encode(5, 47, src, values);
    const qlfr::Matrix matrix{5, 47, src, data};
    const auto b = test::random_values(5 * 2, 576);
    const auto a = test::random_values(2 * 47, 814);
    const std::array adapters{qlfr::Adapter{2, -1.5f, b, a}};
    test::Floats scratch(5 * 47);
    test::Bytes out(qlfr::encoded_size(dst, 5, 47));
    const auto result = qlfr::fold(matrix, adapters, {dst, out}, scratch, {3});
    CHECK(result);
    const auto base = test::decode(matrix);
    const auto merged = test::reference(matrix, adapters);
    const auto folded = test::decode({5, 47, dst, out});
    double original_error = 0, error = 0, worst = 0, signal = 0, output = 0, dot = 0;
    for (std::size_t i = 0; i < merged.size(); ++i) {
        const double x = merged[i], y = folded[i];
        signal += x * x;
        output += y * y;
        dot += x * y;
        worst = std::max(worst, std::abs(x - y));
        original_error += (x - base[i]) * (x - base[i]);
        error += (x - y) * (x - y);
    }
    const auto& m = result.metrics;
    CHECK(m.max_abs_error == worst);
    CHECK(::close_to(m.cosine, dot / (std::sqrt(signal) * std::sqrt(output))));
    CHECK(::close_to(m.sqnr_before_db, 10 * std::log10(signal / original_error)));
    CHECK(::close_to(m.sqnr_db, 10 * std::log10(signal / error)));
    CHECK(::close_to(m.sqnr_delta_db, m.sqnr_db - m.sqnr_before_db));

    const auto exact = qlfr::estimate(matrix, {}, src, scratch);
    CHECK(exact && exact.metrics.cosine == 1 && exact.metrics.max_abs_error == 0);
    CHECK(std::isinf(exact.metrics.sqnr_db) && exact.metrics.sqnr_delta_db == 0);
    const auto loss = qlfr::estimate(matrix, {}, dst, scratch);
    CHECK(loss && loss.metrics.sqnr_delta_db == -std::numeric_limits<double>::infinity());
    const test::Bytes zeros(17);
    const qlfr::Matrix z{1, 1, dst, zeros};
    const auto zero = qlfr::estimate(z, {}, dst, scratch);
    CHECK(zero && zero.metrics.cosine == 1 && zero.metrics.sqnr_delta_db == 0);
    const test::Floats left{1}, right{0x1p-30f};
    const std::array tiny{qlfr::Adapter{1, 1, left, right}};
    const auto lost = qlfr::estimate(z, tiny, qlfr::Format::q8_0, scratch);
    CHECK(lost && lost.metrics.cosine == 0 && lost.metrics.sqnr_db == 0);
    const auto gain = qlfr::estimate(z, tiny, src, scratch);
    CHECK(gain && gain.metrics.sqnr_delta_db == std::numeric_limits<double>::infinity());
}
