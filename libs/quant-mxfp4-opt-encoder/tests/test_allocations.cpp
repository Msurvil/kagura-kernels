#include "check.hpp"

#include <atomic>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t bytes) {
    ++allocations;
    if (void* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc{};
}

void* allocate_aligned(std::size_t bytes, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    if (void* p = _aligned_malloc(bytes ? bytes : 1, a)) return p;
#else
    if (bytes > std::numeric_limits<std::size_t>::max() - a) throw std::bad_alloc{};
    if (void* p = std::aligned_alloc(a, bytes ? (bytes + a - 1) / a * a : a)) return p;
#endif
    throw std::bad_alloc{};
}

void free_aligned(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

template<class T>
void run() {
    std::array<mxfp4::Block, 8> blocks;
    std::array<T, 256> x, weights, out;
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<T>(i) / 11;
        weights[i] = static_cast<T>(i % 9);
    }
    for (auto backend : {mxfp4::Backend::Scalar, mxfp4::Backend::Auto, mxfp4::Backend::Avx2}) {
        if (backend == mxfp4::Backend::Avx2 && !mxfp4::avx2_available()) continue;
        for (auto mode : test::modes) {
            auto w = mode == mxfp4::Mode::ImportanceWeighted
                   ? std::span<const T>(weights) : std::span<const T>{};
            for (std::uint64_t i = 0; i < 64; ++i) {
                CHECK(mxfp4::encode(x, blocks, {mode, backend, i}, w));
                CHECK(mxfp4::decode(blocks, out, backend));
                CHECK(out.back() > 0);
            }
        }
    }
}

} // namespace

void* operator new(std::size_t n) { return ::allocate(n); }
void* operator new[](std::size_t n) { return ::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return ::allocate_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::allocate_aligned(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { ::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::free_aligned(p); }

int main() {
    const auto before = allocations.load();
    ::run<float>();
    ::run<double>();
    CHECK(allocations.load() == before);
}
