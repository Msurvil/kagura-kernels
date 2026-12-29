#include "check.hpp"
#include "longctx/attention.hpp"

#include <array>
#include <atomic>
#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

static std::atomic_size_t allocations{0};

void* operator new(std::size_t bytes) {
    ++allocations;
    if (void* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t bytes, std::align_val_t alignment) {
    ++allocations;
    auto a = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    void* p = _aligned_malloc(bytes ? bytes : 1, a);
#else
    void* p = std::aligned_alloc(a, bytes ? (bytes + a - 1) / a * a : a);
#endif
    if (p) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    using namespace longctx;
    constexpr std::size_t dim = 17, n = 4097;
    ElasticKvArena arena(dim);
    arena.create(0);
    arena.resize(0, n);
    std::vector<float> keys(n * dim, 1);
    SparseBlockIndex index(dim, n);
    QueryWorkspace query_work(block_count(n));
    AttentionWorkspace attention(n);
    std::array<float, dim> query{1}, output{};
    const auto start = allocations.load();
    for (int rep = 0; rep < 32; ++rep) {
        arena.resize(0, n - 70);
        arena.resize(0, n);
        arena.write(0, 0, keys, keys);
        index.clear();
        index.append(keys);
        auto view = arena.read(0);
        auto ids = index.select(query, 8, query_work);
        CHECK(ids.size() == 8 && ids.front() == 0);
        attention.sparse(view, query, ids, output);
        CHECK(output[0] == 1);
        attention.dense(view, query, output);
        CHECK(output[0] == 1);
    }
    CHECK(start > 0 && allocations.load() == start);
}
