#pragma once
#include <kquant/kquant.hpp>

namespace kquant::detail {

inline constexpr std::size_t slice_blocks = 20;

struct Job {
    Shape shape;
    const void* weights;
    const Q8_1* input;
    float* output;
};

using Kernel = void (*)(const Job&, std::size_t begin, std::size_t end) noexcept;

template<Weight W> void scalar(const Job&, std::size_t, std::size_t) noexcept;
template<Weight W> void avx2(const Job&, std::size_t, std::size_t) noexcept;
template<Weight W> void vnni(const Job&, std::size_t, std::size_t) noexcept;

void validate(Shape shape, std::size_t weights, std::size_t input, std::size_t output,
              std::size_t input_columns_per_element);

} // namespace kquant::detail
