// SPDX-License-Identifier: MIT
#include <lora_rank_adapter_simd/lora.hpp>

#include <array>
#include <cstdlib>
#include <new>

namespace {
std::size_t calls = 0;
}

void* operator new(std::size_t size) {
    ++calls;
    if (void* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
    using namespace lora;
    std::array<float, 8 * 13> w{}, x{}, y{};
    std::array<float, 8 * 8> scratch{};
    std::array<std::size_t, 10> grouping{};
    w.fill(1);
    x.fill(1);
    const LoraAdapterView view{13, 13, 8, 8, Weights::fp32(w), Weights::fp32(w)};
    const LoraAdapterView views[]{view, view};
    const std::int32_t ids[]{1, 0, 1, 0, 1, -1, 1, 0};
    const auto start = calls;
    for (auto backend : {Backend::Auto, Backend::Scalar, Backend::AVX2}) {
        if (!backend_available(backend)) continue;
        y.fill(0);
        if (lora_apply_single(view, 8, x, y, scratch, backend) != Status::Ok) return 1;
        if (lora_apply_batched_heterogeneous(views, ids, x, y, scratch, grouping, backend)
            != Status::Ok) return 1;
        if (y[0] != 208 || y[5 * 13] != 104) return 1;
    }
    return calls == start ? 0 : 1;
}
