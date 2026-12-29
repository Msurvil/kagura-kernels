#include "support.hpp"

#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;

void* allocate(std::size_t size, std::size_t alignment = 0) {
    ++allocations;
    if (!size) size = 1;
    void* p = nullptr;
    if (!alignment) {
        p = std::malloc(size);
    } else {
#ifdef _MSC_VER
        p = _aligned_malloc(size, alignment);
#else
        const auto rounded = (size + alignment - 1) / alignment * alignment;
        if (rounded >= size) p = std::aligned_alloc(alignment, rounded);
#endif
    }
    if (!p) throw std::bad_alloc();
    return p;
}

void release_aligned(void* p) noexcept {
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
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }

using namespace qlora;

template<Adapter T>
void verify(Backend backend) {
    using Real = Compute<T>;
    constexpr Shape shape{67, 129, 13, 9};
    Plan<T> plan(shape, 1, backend);
    const auto memory = plan.memory();
    const auto before = allocations;
    test::Fixture<T> f(shape);
    CHECK(allocations > before);
    CHECK(memory.adapter_bytes == (f.a.size() + f.b.size()) * sizeof(T));
    CHECK(memory.adapter_gradient_bytes == (f.da.size() + f.db.size()) * sizeof(Real));
    CHECK(memory.activation_bytes == 2 * (f.x.size() + f.y.size()) * sizeof(Real));
    CHECK(memory.packed_bytes == f.base.size() * 17);
    CHECK(memory.forward_workspace_bytes == shape.batch * shape.r * sizeof(Real));
    CHECK(memory.backward_workspace_bytes == f.scratch.size() * sizeof(Real));

    const auto start = allocations;
    Workspace<Real> space(f.scratch);
    CHECK(space.peak_bytes() == 0);
    plan.forward(f.weights(), f.x, f.y, space);
    CHECK(space.peak_bytes() == memory.forward_workspace_bytes);
    for (int i = 0; i < 5; ++i) {
        plan.backward(f.weights(), f.x, f.dy, f.grads(), space);
        plan.forward(f.weights(), f.x, f.y, space);
    }
    CHECK(space.peak_bytes() == memory.backward_workspace_bytes);
    CHECK(allocations == start);
}

int main() {
    for (auto backend : {Backend::scalar, Backend::automatic}) {
        verify<float>(backend);
        verify<BFloat16>(backend);
        verify<double>(backend);
    }
    const auto m = Plan<float>({2048, 2048, 16, 8}, 16).memory();
    CHECK(m.packed_bytes == 2228224);
    CHECK(m.adapter_bytes == 262144);
    CHECK(m.adapter_gradient_bytes == m.adapter_bytes);
    CHECK(m.dense_parameter_bytes == 64 * m.adapter_bytes);
    CHECK(m.backward_workspace_bytes == 1024);
    CHECK(m.activation_bytes == 262144);
}
