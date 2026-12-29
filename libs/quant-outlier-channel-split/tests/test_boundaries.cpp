#include "check.hpp"
#include "ocs/split.hpp"

#include <array>
#include <limits>
#include <stdexcept>

int main() {
    using Invalid = std::invalid_argument;
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr auto huge = std::numeric_limits<std::size_t>::max();
    constexpr std::array values{1.f, 2.f, 3.f, 4.f}, bad{nan, 0.f, 0.f, inf};
    const ocs::MatrixView matrix{values, 2, 2};
    const ocs::Channels channels(2, std::array{0u});

    CHECK(test::throws<Invalid>([] { ocs::Channels c(0); }));
    CHECK(test::throws<Invalid>([] { ocs::Channels c(2, std::array{1u, 1u}); }));
    CHECK(test::throws<Invalid>([] { ocs::Channels c(2, std::array{2u}); }));
    CHECK(test::throws<Invalid>([] { ocs::score_channels({}); }));
    CHECK(test::throws<Invalid>([&] { ocs::score_channels({values, huge, 2}); }));
    CHECK(test::throws<Invalid>([&] { ocs::score_channels({values, 2, 3}); }));
    CHECK(test::throws<Invalid>([&] { ocs::score_channels(matrix, {values, 1, 4}); }));
    CHECK(test::throws<Invalid>([&] { ocs::score_channels(matrix, {bad, 2, 2}); }));
    CHECK(test::throws<Invalid>([&] { ocs::score_channels({bad, 2, 2}); }));
    for (double pct : {-1., 100.01, static_cast<double>(nan)}) {
        CHECK(test::throws<Invalid>([&] { ocs::detect_channels(matrix, {.top_pct = pct}); }));
    }
    CHECK(test::throws<Invalid>([&] {
        ocs::detect_channels(matrix, {.selection = ocs::Selection::threshold, .tau = inf});
    }));
    CHECK(test::throws<Invalid>([&] { ocs::repack(matrix, ocs::Channels(4)); }));
    CHECK(test::throws<Invalid>([&] { ocs::repack({bad, 2, 2}, channels); }));
    CHECK(test::throws<Invalid>([&] { ocs::repack({bad, 2, 2}, ocs::Channels(2)); }));
    CHECK(test::throws<Invalid>([&] {
        ocs::repack(matrix, channels, {.bulk = static_cast<ocs::BulkFormat>(3)});
    }));
    const auto p = ocs::repack(matrix, channels);
    std::array<float, 2> row{}, output{};
    std::array<float, 1> one{1.f};
    CHECK(test::throws<Invalid>([&] { ocs::unpack(p, row); }));
    CHECK(test::throws<Invalid>([&] { ocs::split_channels(channels, row, one, row); }));
    CHECK(test::throws<Invalid>([&] { ocs::split_channels(channels, row, one, one); }));
    CHECK(test::throws<Invalid>([&] { ocs::restore_channels(channels, {}, one, row); }));
    CHECK(test::throws<Invalid>([&] { ocs::split_gemv(p, {}, one, output); }));
    CHECK(test::throws<Invalid>([&] { ocs::split_gemv(p, one, row, output); }));
    CHECK(test::throws<Invalid>([&] { ocs::split_gemv(p, one, one, one); }));
    CHECK(test::throws<Invalid>([&] { ocs::split_gemv(p, std::span(row).first(1), one, row); }));
    CHECK(test::throws<Invalid>([&] { ocs::split_gemv(p, one, one, output, static_cast<ocs::Kernel>(7)); }));
    if (!ocs::avx2_available()) {
        CHECK(test::throws<std::runtime_error>([&] {
            ocs::split_gemv(p, one, one, output, ocs::Kernel::avx2);
        }));
    }

    constexpr auto max = std::numeric_limits<float>::max();
    constexpr auto tiny = std::numeric_limits<float>::denorm_min();
    constexpr std::array extremes{max, -max, 0.6f * max, -max, tiny, -tiny};
    for (auto type : {ocs::OutlierFormat::fp16, ocs::OutlierFormat::bf16})
        CHECK(test::throws<std::overflow_error>([&] {
            ocs::repack({extremes, 3, 2}, channels, {.outlier = type});
        }));
    for (auto type : {ocs::BulkFormat::q4, ocs::BulkFormat::q2}) {
        const auto packed = ocs::repack({extremes, 3, 2}, ocs::Channels(2), {.bulk = type});
        std::array<float, 6> restored{};
        ocs::unpack(packed, restored);
        for (auto v : restored) CHECK(std::isfinite(v));
        CHECK(restored[4] == tiny && restored[5] == -tiny);
    }
}
