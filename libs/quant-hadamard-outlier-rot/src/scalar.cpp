#include "kernels.hpp"

namespace qhr::detail {

template<class T>
void scalar(T* row, std::size_t dimension, std::size_t block_size, T scale,
            const T* signs, bool inverse) noexcept {
    for (std::size_t base = 0; base < dimension; base += block_size) {
        T* x = row + base;
        if (signs && !inverse) {
#ifdef _MSC_VER
#pragma loop(no_vector)
#endif
            for (std::size_t i = 0; i < block_size; ++i) {
                x[i] *= signs[base + i];
            }
        }

        for (std::size_t stride = 1; stride < block_size; stride *= 2) {
            for (std::size_t j = 0; j < block_size; j += 2 * stride) {
#ifdef _MSC_VER
#pragma loop(no_vector)
#endif
                for (std::size_t k = j; k < j + stride; ++k) {
                    const T a = x[k];
                    const T b = x[k + stride];
                    x[k] = a + b;
                    x[k + stride] = a - b;
                }
            }
        }

#ifdef _MSC_VER
#pragma loop(no_vector)
#endif
        for (std::size_t i = 0; i < block_size; ++i) {
            x[i] *= scale;
            if (signs && inverse) {
                x[i] *= signs[base + i];
            }
        }
    }
}

template void scalar(float*, std::size_t, std::size_t, float, const float*, bool) noexcept;
template void scalar(double*, std::size_t, std::size_t, double, const double*, bool) noexcept;

} // namespace qhr::detail
