// SPDX-License-Identifier: MIT
#pragma once

#include <k8v4/k8v4.hpp>

namespace fp16 {

struct Block {
    std::uint16_t data[k8v4::block_size];
};
static_assert(sizeof(Block) == 64);

struct Ops {
    const char* name;
    void (*pack)(const float*, Block*, std::size_t) noexcept;
    float (*dot)(const float*, const Block*, std::size_t) noexcept;
    void (*accum)(const Block*, float, float*, std::size_t) noexcept;
    void (*decode)(const float*, const Block*, const Block*, float*,
                   std::size_t, std::size_t) noexcept;
};

#ifdef K8V4_AVX2
extern const Ops f16c;
#endif

}  // namespace fp16
