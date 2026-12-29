// SPDX-License-Identifier: MIT
#include "../support/data.hpp"

#include <cstdlib>
#include <new>

namespace {
unsigned allocations = 0;
}

void* operator new(std::size_t size) {
    ++allocations;
    if (void* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

int main() {
    const mhc::Config c{8, 5120, 20};
    sample::Data<sample::BF> d(c);
    sample::Result<sample::BF> result(c);
    std::vector<float> scratch(d.x.size());
    const unsigned before = allocations;
    for (int step = 0; step < sample::layers; ++step) {
        mhc::mhc_sinkhorn_pre_rmsnorm(c, d.layer, result.pre(d));
        mhc::mhc_post_expand_residual(c, d.layer, result.post(d));
        mhc::split_pre(c, d.layer, result.pre(d), scratch.data());
        mhc::split_post(c, d.layer, result.post(d), scratch.data());
    }
    return before > 0 && before == allocations ? 0 : 1;
}
