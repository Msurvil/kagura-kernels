#include "test.hpp"

#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {

std::size_t allocations = 0;

void* allocate(std::size_t bytes) {
    ++allocations;
    if (void* p = std::malloc(bytes == 0 ? 1 : bytes)) return p;
    throw std::bad_alloc();
}

void* aligned_allocate(std::size_t bytes, std::align_val_t alignment) {
    ++allocations;
    const auto n = static_cast<std::size_t>(alignment);
#ifdef _MSC_VER
    if (void* p = _aligned_malloc(bytes == 0 ? 1 : bytes, n)) return p;
#else
    const auto rounded = bytes == 0 ? n : (bytes + n - 1) / n * n;
    if (void* p = std::aligned_alloc(n, rounded)) return p;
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

void* operator new(std::size_t bytes) { return ::allocate(bytes); }
void* operator new[](std::size_t bytes) { return ::allocate(bytes); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t n, std::align_val_t a) { return ::aligned_allocate(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::aligned_allocate(n, a); }
void operator delete(void* p, std::align_val_t) noexcept { ::aligned_release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::aligned_release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::aligned_release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::aligned_release(p); }

int main() {
    test::Generator random;
    std::array<float, 256> values{}, importance{};
    for (auto& x : values) x = random.laplace();
    for (auto& w : importance) w = float(random.uniform());
    const auto start = allocations;
    qmse::Options options;
    options.cosine_weight = 0.3;
    for (auto backend : {qmse::Backend::automatic, qmse::Backend::scalar}) {
        options.backend = backend;
        for (auto method : test::methods) {
            options.method = method;
            for (auto mode : test::modes) {
                options.mode = mode;
                for (int bits : test::bits) {
                    options.bits = bits;
                    for (auto n : test::sizes) {
                        const auto x = std::span(values).first(n);
                        const auto w = std::span(importance).first(n);
                        CHECK(qmse::optimize(x, options).status == qmse::Status::ok);
                        const auto result = qmse::optimize(x, options, w);
                        CHECK(result.status == qmse::Status::ok);
                        CHECK(qmse::evaluate(x, result.best.ratio, options, w).status == qmse::Status::ok);
                    }
                }
            }
        }
    }
    CHECK(allocations == start);
}
