#include "support.hpp"

#include <barrier>
#include <thread>

namespace mq = moe_quant;

int main() {
    constexpr std::size_t m = 5, h = 4099, k = 8, rounds = 64;
    const auto input = test::input<mq::BFloat16>(m * h);
    const auto alternate = test::input<mq::BFloat16>(m * h, 531);
    mq::ParallelQuantDispatcher dispatcher(4);
    mq::ParallelQuantDispatcher reference(1, mq::Backend::scalar);
    mq::ParallelQuantDispatcher other_reference(1, mq::Backend::scalar);
    const auto expected = reference.quantize(input, m, h);
    const auto other = other_reference.quantize(alternate, m, h);
    std::barrier<> phase(k);
    std::array<std::thread, k> experts;
    std::array<const mq::Block32*, k> buffers{};
    for (std::size_t i = 0; i < k; ++i) {
        experts[i] = std::thread([&, i] {
            for (std::size_t step = 0; step < rounds; ++step) {
                phase.arrive_and_wait();
                const auto& values = step % 2 == 0 ? input : alternate;
                const auto& gold = step % 2 == 0 ? expected : other;
                const auto batch = dispatcher.quantize_cached({7, step, 31}, values, m, h);
                buffers[i] = &batch.block(0, 0);
                for (std::size_t row = 0; row < m; ++row) {
                    for (auto col = i; col < batch.blocks_per_row(); col += k) {
                        test::same_block(batch.block(row, col), gold.block(row, col));
                    }
                }
                // All experts finish reading before anyone can replace the key.
                phase.arrive_and_wait();
            }
        });
    }
    for (auto& expert : experts) expert.join();
    for (const auto* address : buffers) test::check(address == buffers.front());
    test::check(dispatcher.stats().quantized_batches == rounds);
    test::check(dispatcher.stats().cache_hits == rounds * (k - 1));

    // Repeatedly start a cold pool, issue back-to-back work and join it.
    for (int repeat = 0; repeat < 10; ++repeat) {
        mq::ParallelQuantDispatcher pool(7);
        for (int i = 0; i < 50; ++i) {
            const auto batch = pool.quantize(input, m, h);
            test::same_block(batch.block(4, 128), expected.block(4, 128));
        }
    }
}
