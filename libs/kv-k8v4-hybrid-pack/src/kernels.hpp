// SPDX-License-Identifier: MIT
#pragma once

#include <k8v4/k8v4.hpp>

namespace k8v4::detail {

// Counts are in blocks. Decode takes blocks per token and token count.
struct Kernels {
    void (*pack_k)(const float*, BlockK8*, std::size_t) noexcept;
    void (*unpack_k)(const BlockK8*, float*, std::size_t) noexcept;
    void (*pack_v)(const float*, BlockV4*, std::size_t) noexcept;
    void (*unpack_v)(const BlockV4*, float*, std::size_t) noexcept;
    float (*dot)(const float*, const BlockK8*, std::size_t) noexcept;
    void (*accum)(const BlockV4*, float, float*, std::size_t) noexcept;
    void (*decode)(const float*, const BlockK8*, const BlockV4*, float*,
                   std::size_t, std::size_t) noexcept;
};

extern const Kernels scalar;
#ifdef K8V4_AVX2
extern const Kernels avx2;
#endif

}  // namespace k8v4::detail
