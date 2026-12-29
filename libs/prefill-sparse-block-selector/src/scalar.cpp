#include "kernels.hpp"

#include <cmath>
#include <type_traits>

namespace prefill::detail {

template<class T>
void scalar_tile(std::span<const float> q, const float* values, const float* minima,
                 T* out) noexcept {
    for (std::size_t lane = 0; lane < width; ++lane) {
        T sum = 0;
        for (std::size_t d = 0; d < q.size(); ++d) {
            const float* endpoint = minima && std::signbit(q[d]) ? minima : values;
            const float k = endpoint[d * width + lane];
            if constexpr (std::is_same_v<T, double>) {
                // The product of two binary32 numbers is exact in binary64.
                sum += static_cast<double>(q[d]) * static_cast<double>(k);
            } else {
                sum = std::fma(q[d], k, sum);
            }
        }
        out[lane] = sum;
    }
}

template void scalar_tile(std::span<const float>, const float*, const float*, double*) noexcept;
template void scalar_tile(std::span<const float>, const float*, const float*, float*) noexcept;

} // namespace prefill::detail
