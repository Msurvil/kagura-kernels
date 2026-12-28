// SPDX-License-Identifier: MIT
#include "simd_rmsnorm_rope.hpp"

#include <cstdlib>
#include <initializer_list>
#include <new>

// Keep these replacements in their own executable. Exercise dispatch on its
// first call as well as the steady state, with only automatic storage.
namespace {
bool watching = false;
void* allocate(std::size_t size) {
    if (watching) std::abort();
    if (auto* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}
}

void* operator new(std::size_t size) { return allocate(size); }
void* operator new[](std::size_t size) { return allocate(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {
using namespace simd_rmsnorm_rope;

template<Element T>
void exercise() {
    T x[256]{}, w[256]{}, r[256]{}, y[256]{};
    float c[128], s[128];
    const std::int32_t pos[]{0};
    const RopeTables tables{c, s, 1, 256};
    for (auto backend : {Backend::Auto, Backend::Scalar}) {
        if (rmsnorm(x, w, y, 1, 256, 1e-6f, backend) != Status::Ok ||
            rmsnorm_residual(x, r, w, y, 1, 256, 1e-6f, backend) != Status::Ok ||
            rope_precompute_tables(c, s, 1, 256, {Scaling::YaRN}) != Status::Ok ||
            rope_apply(x, y, {1, 1, 256}, pos, tables, Layout::GPTJ, backend) != Status::Ok ||
            rmsnorm_rope_fused(x, w, y, {1, 1, 256}, pos, tables, Layout::NeoX, 1e-6f, backend)
                != Status::Ok) std::abort();
    }
}
}

int main() {
    watching = true;
    exercise<float>();
    exercise<fp16>();
    exercise<bf16>();
    watching = false;
}
