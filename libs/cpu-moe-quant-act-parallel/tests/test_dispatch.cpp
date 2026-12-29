#include "support.hpp"

namespace mq = moe_quant;

int main() {
    for (std::size_t threads = 1; threads <= 8; ++threads) {
        mq::ParallelQuantDispatcher dispatcher(threads);
        const auto expected = mq::avx2_fma_available() ? mq::Backend::avx2_fma : mq::Backend::scalar;
        test::check(dispatcher.backend() == expected);
        std::uint64_t completed = 0;
        for (std::size_t m : {1, 4, 2, 5, 3, 8, 1}) {
            for (std::size_t h : {2048, 2081, 4096, 5120, 8192}) {
                const auto input = test::input<float>(m * h, 137 + static_cast<unsigned>(completed));
                const auto batch = dispatcher.quantize(input, m, h);
                const auto stats = dispatcher.stats();
                test::check(stats.quantized_batches == ++completed && stats.cache_hits == 0);
                test::check(stats.last_workers == ((m == 1 || m * h < 8192) ? 1 : threads));
                test::check(batch.chunks_per_row() == (h + 255) / 256);
                test::verify(batch, input);

                std::uintptr_t next_line = 0;
                for (std::size_t row = 0; row < m; ++row) {
                    std::size_t visited = 0;
                    for (std::size_t i = 0; i < batch.chunks_per_row(); ++i) {
                        const auto chunk = batch.chunk(row, i);
                        const auto address = reinterpret_cast<std::uintptr_t>(chunk.data());
                        test::check(address % 64 == 0 && address >= next_line);
                        next_line = address + chunk.size_bytes();
                        for (const auto& block : chunk) {
                            test::check(&block == &batch.block(row, visited++));
                        }
                    }
                    test::check(visited == (h + 31) / 32);
                }
            }
        }
    }
}
