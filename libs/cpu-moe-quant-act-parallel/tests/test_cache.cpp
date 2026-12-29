#include "support.hpp"

namespace mq = moe_quant;

int main() {
    mq::ParallelQuantDispatcher dispatcher(4);
    constexpr std::size_t m = 5, h = 5120;
    auto values = test::input<float>(m * h);
    const auto bf = test::input<mq::BFloat16>(m * h);
    auto key = mq::CacheKey{12, 93, 0x800000000000000fULL};
    const auto first = dispatcher.quantize_cached(key, values, m, h);
    test::verify(first, values);
    const auto original = first.block(0, 0);

    // The key is authoritative. A hit must not read or re-quantize the input.
    values[0] = 16384.0f;
    for (int expert = 1; expert < 16; ++expert) {
        const auto hit = dispatcher.quantize_cached(key, values, m, h);
        test::check(&hit.block(0, 0) == &first.block(0, 0));
        test::same_block(hit.block(0, 0), original);
        test::check(dispatcher.stats().last_workers == 0);
    }
    test::check(dispatcher.stats().quantized_batches == 1 && dispatcher.stats().cache_hits == 15);

    ++key.layer_id;
    test::verify(dispatcher.quantize_cached(key, values, m, h), values);
    ++key.step_id;
    test::verify(dispatcher.quantize_cached(key, values, m, h), values);
    key.token_mask ^= 0xc000000000000000ULL;
    test::verify(dispatcher.quantize_cached(key, values, m, h), values);
    test::check(dispatcher.stats().quantized_batches == 4);

    test::verify(dispatcher.quantize_cached(key, bf, m, h), bf);
    test::verify(dispatcher.quantize_cached(key, bf, 10, h / 2), bf);
    dispatcher.invalidate_cache();
    test::verify(dispatcher.quantize_cached(key, bf, 10, h / 2), bf);
    test::verify(dispatcher.quantize(values, m, h), values);
    test::verify(dispatcher.quantize_cached(key, bf, 10, h / 2), bf);
    test::check(dispatcher.stats().quantized_batches == 9 && dispatcher.stats().cache_hits == 15);
}
