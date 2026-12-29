#include "support.hpp"

#include <atomic>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t n, std::size_t alignment = 0) {
    ++allocations;
    if (n == 0) n = 1;
    void* p;
    if (alignment) {
#ifdef _MSC_VER
        p = _aligned_malloc(n, alignment);
#else
        p = std::aligned_alloc(alignment, (n + alignment - 1) / alignment * alignment);
#endif
    } else {
        p = std::malloc(n);
    }
    if (!p) throw std::bad_alloc();
    return p;
}

void free_aligned(void* p) {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
}  // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

int main() {
    const rg::ProbeSuite suite({generated(259, 64, 17), binary()});
    std::array<rg::SampleScore, 64> rows{};
    std::array<rg::Metrics, 2> domains{};
    double checksum = 0;
    const auto before = allocations.load();
    for (auto backend : {rg::Backend::scalar, rg::Backend::automatic}) {
        for (int i = 1; i <= 10; ++i) {
            suite.score_batch(0, i * 0.1, rows, backend);
            const auto summary = suite.evaluate_into(i * 0.1, domains, backend);
            checksum += summary.worst.kl + rows[i].jsd;
        }
    }
    CHECK(allocations.load() == before);
    CHECK(checksum > 0);
}
