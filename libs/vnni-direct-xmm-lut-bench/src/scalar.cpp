#include "kernels.hpp"

namespace xmm_lut::detail {

template<std::size_t N>
void scalar(const Job<N>& job) noexcept {
    const auto [rows, blocks, tokens] = job.shape;
    const auto& table = codebook<N>();
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t m = 0; m < tokens; ++m) {
            std::int32_t sum = 0;
            for (std::size_t k = 0; k < blocks; ++k) {
                const auto& w = job.weights[row * blocks + k];
                const auto& x = job.activations[m * blocks + k].values;
                for (std::size_t group = 0; group < keys_per_block; ++group) {
                    const auto lanes = table.entries[w.key(group)].lanes();
                    for (std::size_t j = 0; j < 8; ++j)
                        sum += lanes[j] * x[8 * group + j];
                }
            }
            job.output[row * tokens + m] = {sum, static_cast<float>(sum) * job.scale};
        }
    }
}

template void scalar(const Job<256>&) noexcept;
template void scalar(const Job<2048>&) noexcept;

} // namespace xmm_lut::detail
