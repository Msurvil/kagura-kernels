#include "support.hpp"

#include <new>
#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t n) {
    ++allocations;
    if (auto* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t n, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
    if (n == 0) n = 1;
#if defined(_MSC_VER)
    auto* p = _aligned_malloc(n, a);
#else
    auto* p = std::aligned_alloc(a, ((n + a - 1) / a) * a);
#endif
    if (p) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    test::Model model(61, 103, 5);
    test::Values matrix(model.base.size());
    test::Distribution data(model.o, 64);
    const auto before = allocations;
    for (auto backend : {dora::Backend::scalar, dora::Backend::automatic}) {
        for (int i = 0; i < 25; ++i) {
            dora::effective_weights(model.weights(), matrix, backend);
            model.project(backend);
            const auto loss = dora::distill(data.teacher(), model.y, model.dy, {}, backend);
            CHECK(std::isfinite(loss.total));
            model.differentiate(dora::NormGradient::exact, backend);
            model.differentiate(dora::NormGradient::stop, backend);
        }
    }
    CHECK(allocations == before);
}
