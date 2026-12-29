#include "support.hpp"

#include <limits>
#include <stdexcept>

namespace mq = moe_quant;

int main() {
    using Invalid = std::invalid_argument;
    using Range = std::out_of_range;
    constexpr auto huge = std::numeric_limits<std::size_t>::max();
    test::expect_throw<Invalid>([] { mq::ParallelQuantDispatcher invalid(0); });
    test::expect_throw<Invalid>([] { mq::ParallelQuantDispatcher invalid(huge); });

    const auto fp = test::input<float>(2048);
    const auto bf = test::input<mq::BFloat16>(2049);
    test::expect_throw<Invalid>([&] { (void)mq::quantize_block(fp); });
    test::expect_throw<Invalid>([&] { (void)mq::quantize_block(bf); });
    if (!mq::avx2_fma_available()) {
        test::expect_throw<std::runtime_error>([] {
            mq::ParallelQuantDispatcher invalid(1, mq::Backend::avx2_fma);
        });
    }

    mq::ParallelQuantDispatcher dispatcher(2);
    const mq::CacheKey key{};
    auto view = dispatcher.quantize_cached(key, fp, 1, 2048);
    test::expect_throw<Invalid>([&] { (void)dispatcher.quantize(std::span<const float>{}, 0, 2048); });
    const auto oversized = test::input<float>(65 * 2048);
    test::expect_throw<Invalid>([&] { (void)dispatcher.quantize(oversized, 65, 2048); });
    test::expect_throw<Invalid>([&] { (void)dispatcher.quantize(fp, huge, huge); });
    test::expect_throw<Invalid>([&] {
        (void)dispatcher.quantize(std::span(oversized).first(2047), 1, 2047);
    });
    test::expect_throw<Invalid>([&] {
        (void)dispatcher.quantize(std::span(oversized).first(8193), 1, 8193);
    });
    test::expect_throw<Invalid>([&] { (void)dispatcher.quantize(bf, 1, 2048); });
    test::expect_throw<Invalid>([&] { (void)dispatcher.quantize(fp, 1, 2049); });
    test::expect_throw<Invalid>([&] {
        (void)dispatcher.quantize_cached(key, std::span(fp).first(2047), 1, 2048);
    });
    test::verify(dispatcher.quantize_cached(key, fp, 1, 2048), fp);
    test::check(dispatcher.stats().cache_hits == 1);

    view = dispatcher.quantize(bf, 1, 2049);
    test::check(view.chunk(0, 8).size() == 1);
    test::expect_throw<Range>([&] { (void)view.chunk(1, 0); });
    test::expect_throw<Range>([&] { (void)view.chunk(0, 9); });
    test::expect_throw<Range>([&] { (void)view.block(0, 65); });
    test::expect_throw<Range>([&] { (void)view.block(1, 0); });
    test::expect_throw<Range>([&] { (void)view.block(0, huge); });
}
