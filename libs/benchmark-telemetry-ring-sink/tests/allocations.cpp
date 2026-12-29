// SPDX-License-Identifier: MIT
#include "telemetry/sink.hpp"

#include <cstdlib>
#include <iostream>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
// Scope the audit to the producer thread. The worker is free to allocate stage
// histograms and JSON buffers while record() is running.
thread_local bool auditing = false;
thread_local std::size_t allocations = 0;

void* allocate(std::size_t size, std::size_t alignment = 0) {
    if (auditing) {
        ++allocations;
    }
    if (!size) {
        size = 1;
    }
    void* p = nullptr;
    if (!alignment) {
        p = std::malloc(size);
    } else {
#ifdef _MSC_VER
        p = _aligned_malloc(size, alignment);
#else
        if (size <= SIZE_MAX - (alignment - 1)) {
            const auto rounded = (size + alignment - 1) & ~(alignment - 1);
            p = std::aligned_alloc(alignment, rounded);
        }
#endif
    }
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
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
void* operator new(std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
    try { return ::operator new(n); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
    return ::operator new(n, std::nothrow);
}
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    try { return ::operator new(n, a); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    return ::operator new(n, a, std::nothrow);
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { aligned_release(p); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { aligned_release(p); }

int main() {
    using namespace std::chrono_literals;
    // Positive control for both ordinary and over-aligned allocations.
    auditing = true;
    ::operator delete(::operator new(16));
    ::operator delete[](::operator new[](128, std::align_val_t{64}), std::align_val_t{64});
    auditing = false;
    if (allocations != 2) {
        return 1;
    }
    allocations = 0;
    constexpr unsigned records = 1u << 20;
    const auto output = "allocation-audit.json";
    telemetry::AsyncSink sink({output, records, 1h});
    telemetry::SpscRing full(1);
    if (!full.try_push({42, 1, 0})) {
        return 1;
    }
    unsigned accepted = 0;
    auditing = true;
    for (unsigned i = 0; i < records; ++i) {
        accepted += sink.record(i % 6, i + 1);
    }
    for (unsigned i = 0; i < 1000; ++i) {
        accepted += full.try_push({1, 1, i});
    }
    auditing = false;
    const auto& final = sink.stop();
    std::filesystem::remove(output);
    std::cout << "accepted=" << accepted << " overflow=" << full.dropped()
              << " producer allocations=" << allocations << '\n';
    return allocations == 0 && accepted == records && final.dropped == 0 && full.dropped() == 1000
           ? 0 : 1;
}
