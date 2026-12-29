#include "kernels.hpp"

#include <type_traits>

namespace prefill::detail {
namespace {

template<class Out, class In>
void convert(Out* dst, const In* src, std::size_t count) noexcept {
#if defined(_MSC_VER)
#pragma loop(no_vector)
#endif
    for (std::size_t i = 0; i < count; ++i) {
        if constexpr (std::is_same_v<Out, BFloat16>) {
            dst[i] = BFloat16{static_cast<float>(src[i])};
        } else {
            dst[i] = static_cast<Out>(src[i]);
        }
    }
}

template<class In>
void blend(double* dst, const In* src, std::size_t count, double a, double b) noexcept {
#if defined(_MSC_VER)
#pragma loop(no_vector)
#endif
    for (std::size_t i = 0; i < count; ++i) {
        dst[i] = dst[i] * a + src[i] * b;
    }
}

} // namespace

const Kernels scalar{convert<double, float>, blend<float>, blend<double>,
                     convert<float, double>, convert<BFloat16, double>};

} // namespace prefill::detail
