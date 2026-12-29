#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#endif

#include "check.hpp"
#include <spec_draft/early_stop_gate.hpp>

#include <array>
#include <cstdlib>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::size_t calls = 0;

void* allocate(std::size_t bytes) {
    ++calls;
    if (auto* p = std::malloc(bytes == 0 ? 1 : bytes)) {
        return p;
    }
    throw std::bad_alloc();
}

void* allocate_aligned(std::size_t bytes, std::align_val_t alignment) {
    ++calls;
    const auto a = static_cast<std::size_t>(alignment);
    bytes = bytes == 0 ? 1 : bytes;
#ifdef _WIN32
    auto* p = _aligned_malloc(bytes, a);
#else
    if (bytes > static_cast<std::size_t>(-1) - (a - 1)) {
        throw std::bad_alloc();
    }
    auto* p = std::aligned_alloc(a, (bytes + a - 1) / a * a);
#endif
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void free_aligned(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate_aligned(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

int main() {
    const auto before = calls;
    for (auto policy : {spec_draft::Policy::confidence, spec_draft::Policy::expected_gain,
                        spec_draft::Policy::ewma}) {
        spec_draft::GateConfig cfg;
        cfg.policy = policy;
        cfg.k_min = 2;
        spec_draft::EarlyStopGate gate(cfg);
        for (std::size_t i = 0; i < 10000; ++i) {
            CHECK(!gate.step(std::array{0.0}));
            CHECK(gate.step(std::array{0.875f, 0.125f}).has_value());
            while (!gate.stopped()) {
                const double p = i % 2 ? 0.95 : 0.51;
                CHECK(gate.step(std::array{p, 1.0 - p}).has_value());
            }
            CHECK(!gate.step(std::array{1.0}));
            CHECK(gate.verify(i % (gate.length() + 1)));
            CHECK(gate.calibration().samples > i);
            gate.discard();
        }
    }
    CHECK(calls == before);
}
