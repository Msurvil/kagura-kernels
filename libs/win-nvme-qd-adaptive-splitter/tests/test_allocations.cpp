#include "check.hpp"
#include "nvme/model.hpp"
#include "nvme/reader.hpp"

#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;

void* allocate(std::size_t bytes) {
    ++allocations;
    if (auto* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc{};
}

void* allocate_aligned(std::size_t bytes, std::align_val_t alignment) {
    ++allocations;
    const auto align = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    if (auto* p = _aligned_malloc(bytes ? bytes : 1, align)) return p;
#else
    void* p = nullptr;
    if (posix_memalign(&p, align, bytes ? bytes : 1) == 0) return p;
#endif
    throw std::bad_alloc{};
}

void release_aligned(void* p) noexcept {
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
void operator delete(void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }

int main() {
    using namespace nvme;
    constexpr std::size_t slab = 256 * kib;
    static std::array<std::byte, max_requests * 2 * slab> source{};
    static std::array<std::array<std::byte, slab>, max_requests> result{};
    alignas(sector_bytes) static std::array<std::byte, 1024 * kib> scratch{};
    std::array<ReadSpan, max_requests> requests{};
    std::array<Buffer, max_requests> outputs{};
    for (std::size_t i = 0; i < requests.size(); ++i) {
        requests[i] = {(max_requests - i - 1) * 2 * slab, slab};
        outputs[i] = result[i];
    }
    source[0] = std::byte{42};
    const MemoryReader memory(source);
    const auto before = allocations;
    AdaptiveQdController controller;
    ReadPlan plan;
    for (std::size_t n = 1; n <= requests.size(); ++n) {
        const auto settings = controller.next();
        CHECK(ReadPlanBuilder().build(std::span(requests).first(n), memory.size(), settings, plan) == PlanError::none);
        CHECK(execute(plan, memory, scratch, std::span(outputs).first(n)));
        CHECK(controller.observe(NvmeModel::measure(plan)));
    }
    CHECK(outputs.back().front() == source.front());
    CHECK(allocations == before);
}
