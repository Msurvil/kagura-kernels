#include "support.hpp"

namespace mq = moe_quant;

template<class T>
void compare_paths(std::size_t m, std::size_t h, mq::ParallelQuantDispatcher& scalar,
                   mq::ParallelQuantDispatcher& single, mq::ParallelQuantDispatcher& multi) {
    const auto input = test::input<T>(m * h, static_cast<std::uint32_t>(m * h));
    const auto gold = scalar.quantize(input, m, h);
    const auto serial = single.quantize(input, m, h);
    const auto parallel = multi.quantize(input, m, h);
    test::check(gold.blocks_per_row() == (h + 31) / 32);
    test::check(parallel.tokens() == m && parallel.hidden() == h);
    for (std::size_t row = 0; row < m; ++row) {
        for (std::size_t col = 0; col < gold.blocks_per_row(); ++col) {
            test::same_block(serial.block(row, col), gold.block(row, col));
            test::same_block(parallel.block(row, col), gold.block(row, col));
        }
    }
}

int main() {
    const auto backend = mq::avx2_fma_available() ? mq::Backend::avx2_fma : mq::Backend::scalar;
    mq::ParallelQuantDispatcher scalar(1, mq::Backend::scalar);
    mq::ParallelQuantDispatcher single(1, backend);
    mq::ParallelQuantDispatcher multi(8, backend);
    test::check(single.backend() == backend && multi.backend() == backend);

    for (auto m : {1, 2, 4, 5, 8, 32, 63, 64}) {
        for (auto h : {2048, 2049, 2303, 5119, 5120, 5121, 8192}) {
            ::compare_paths<float>(m, h, scalar, single, multi);
            ::compare_paths<mq::BFloat16>(m, h, scalar, single, multi);
        }
    }
}
