#include "support.hpp"

#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;

void* allocate(std::size_t n) {
    ++allocations;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}

void* aligned_allocate(std::size_t n, std::align_val_t align) {
    ++allocations;
    const auto a = static_cast<std::size_t>(align);
#ifdef _WIN32
    void* p = _aligned_malloc(n ? n : 1, a);
#else
    void* p = nullptr;
    if (posix_memalign(&p, a, n ? n : 1)) throw std::bad_alloc();
#endif
    if (!p) throw std::bad_alloc();
    return p;
}

void release_aligned(void* p) {
#ifdef _WIN32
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
void operator delete(void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }

int main() {
    std::vector<float> row(131072);
    test::Random rng;
    for (auto& x : row) x = rng.score() + 8;
    const auto record = tk64::extract_top64(row);
    const auto file = test::encode({&record, 1});
    const auto before = allocations;
    tk64::Top64Reader reader(test::bytes(file));
    for (int r = 0; r < 10; ++r) {
        for (auto mode : {tk64::Selection::scalar, tk64::Selection::automatic}) {
            const auto a = tk64::extract_top64(row, mode);
            const auto b = tk64::extract_probabilities(row, mode);
            CHECK(a.ids == b.ids);
            CHECK(reader.read(0).probabilities()[0] > 0);
        }
    }
    CHECK(allocations == before);
}
