#include "check.hpp"

#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {

std::size_t allocations = 0;

void* allocate(std::size_t size) {
    ++allocations;
    if (auto* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}

void* aligned_allocate(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
    size = size ? size : 1;
#ifdef _MSC_VER
    if (auto* p = _aligned_malloc(size, a)) return p;
#else
    if (auto* p = std::aligned_alloc(a, ((size + a - 1) / a) * a)) return p;
#endif
    throw std::bad_alloc();
}

void aligned_release(void* p) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return aligned_allocate(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return aligned_allocate(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }

using namespace mixed_kld;

void run(Backend backend) {
    constexpr std::size_t n = 131072;
    std::vector<float> fp(n, 1), mid(n, 2), c(n, 0);
    std::vector<double> output(n);
    GateConfig config;
    config.backend = backend;
    config.reservoir_size = 11;
    DualTeacherGate gate(n, 3, config);
    const auto before = allocations;
    for (std::size_t i = 0; i < 256; ++i) {
        const auto size = i < 4 ? n - i : 103;
        c[i % size] = i == 0 ? -100.0f : 2.0f;
        log_softmax(Logits(c).first(size), std::span(output).first(size), backend);
        gate.observe(i % 3, Logits(fp).first(size), Logits(mid).first(size),
                     Logits(c).first(size), i % size);
        CHECK(gate.stage_summary(i % 3).has_value());
        CHECK(gate.summary()->count == i + 1);
    }
    gate.reset();
    CHECK(!gate.summary());
    CHECK(allocations == before);
}

int main() { test::backends(run); }
