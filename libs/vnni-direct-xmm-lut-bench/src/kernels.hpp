#pragma once

#include "xmm_lut/gemv.hpp"

namespace xmm_lut::detail {

template<std::size_t N>
struct Job {
    Shape shape;
    const PackedBlock<N>* weights;
    const Q8* activations;
    Result* output;
    float scale;
};

template<std::size_t N>
void scalar(const Job<N>& job) noexcept;

template<std::size_t N>
void avx2(const Job<N>& job, Backend backend) noexcept;

template<std::size_t N>
void avx_vnni(const Job<N>& job, Backend backend) noexcept;

} // namespace xmm_lut::detail
