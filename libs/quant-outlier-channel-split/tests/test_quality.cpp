#include "check.hpp"
#include "ocs/metrics.hpp"
#include "ocs/split.hpp"

#include <array>
#include <limits>
#include <stdexcept>

int main() {
    constexpr std::array ref{3.f, 4.f}, approx{0.f, 4.f}, zero{0.f, 0.f};
    const auto q = ocs::measure(ref, approx);
    CHECK(test::near(q.sqnr_db, 10 * std::log10(25.0 / 9.0)));
    CHECK(test::near(q.cosine, 0.8));
    constexpr auto inf = std::numeric_limits<double>::infinity();
    CHECK(ocs::measure(ref, ref).sqnr_db == inf);
    CHECK(ocs::measure(zero, zero).cosine == 1.0);
    CHECK(ocs::measure(zero, ref).sqnr_db == -inf);
    CHECK(ocs::measure(ref, zero).cosine == 0);
    CHECK(test::throws<std::invalid_argument>([&] { ocs::measure(ref, {}); }));

    constexpr std::size_t n = 128, d = 500;
    std::mt19937 rng(456);
    auto weights = test::values(rng, n * d);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t c = 0; c < 5; ++c)
            weights[i * d + 100 * c + 11] *= 20.f + 7.5f * static_cast<float>(c);
    const ocs::MatrixView matrix{weights, n, d};
    const auto map = ocs::detect_channels(matrix);
    CHECK(map.outlier_indices().size() == 5);
    for (std::size_t j = 0; j < 5; ++j) CHECK(map.outlier_indices()[j] == 100 * j + 11);

    const auto baseline = ocs::repack(matrix, ocs::Channels(d));
    const auto split = ocs::repack(matrix, map);
    std::vector<float> reconstructed(n * d);
    ocs::unpack(baseline, reconstructed);
    const auto uniform = ocs::measure(weights, reconstructed);
    ocs::unpack(split, reconstructed);
    const auto mixed = ocs::measure(weights, reconstructed);
    CHECK(mixed.sqnr_db > uniform.sqnr_db + 8);
    CHECK(mixed.cosine > uniform.cosine + 0.001);
    CHECK(baseline.payload_bytes() == n * (250 + 4 * 16));
    CHECK(split.storage_bytes() == n * (5 * 2 + 248 + 4 * 16) + d * 4);
}
