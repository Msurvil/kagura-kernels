#include "check.hpp"

#include <atomic>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{};
}

void* operator new(std::size_t bytes) {
    ++allocations;
    if (void* p = std::malloc(bytes == 0 ? 1 : bytes)) return p;
    throw std::bad_alloc{};
}

void* operator new(std::size_t bytes, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
    if (bytes == 0) bytes = 1;
#ifdef _MSC_VER
    if (void* p = _aligned_malloc(bytes, a)) return p;
#else
    if (bytes > (std::numeric_limits<std::size_t>::max)() - (a - 1)) throw std::bad_alloc{};
    if (void* p = std::aligned_alloc(a, (bytes + a - 1) / a * a)) return p;
#endif
    throw std::bad_alloc{};
}

void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    using namespace gcfd;
    Graph graph{{Node::tensor({2, {3, 5}}), {Op::shape_of, 0}, {Op::numel, 1},
                 {Op::input_i64}, {Op::add, 2, 3}, {Op::select, 2, 4, 3}}, {5}};
    std::vector<Scratch> scratch(graph.nodes.size());
    const auto before = allocations.load();
    const auto first = gcfd::optimize(graph, scratch);
    const auto second = gcfd::optimize(graph, scratch);
    const auto failure = gcfd::optimize(graph, {});
    CHECK(allocations.load() == before);
    CHECK(first.error == Error::ok && first.folded == 2 && first.removed == 3);
    CHECK(second.error == Error::ok && !second.changed());
    CHECK(failure.error == Error::short_workspace);
    return 0;
}
