#include "test_support.hpp"

#include <atomic>
#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {

std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t size, std::size_t alignment = 0) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    if (size == 0) {
        size = 1;
    }
    void* memory = nullptr;
    if (alignment == 0) {
        memory = std::malloc(size);
    } else {
#ifdef _MSC_VER
        memory = ::_aligned_malloc(size, alignment);
#else
        if (size > static_cast<std::size_t>(-1) - (alignment - 1)) {
            throw std::bad_alloc{};
        }
        memory = std::aligned_alloc(alignment, (size + alignment - 1) / alignment * alignment);
#endif
    }
    if (memory == nullptr) {
        throw std::bad_alloc{};
    }
    return memory;
}

void release_aligned(void* ptr) noexcept {
#ifdef _MSC_VER
    ::_aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

}  // namespace

void* operator new(std::size_t n) { return ::allocate(n); }
void* operator new[](std::size_t n) { return ::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return ::allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return ::allocate(n, static_cast<std::size_t>(a));
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::release_aligned(p); }

int main() {
    std::array<std::uint32_t, 128> counts{};
    std::array<prefill::Block, 2048> blocks{};
    std::array<prefill::ExpertKind, 128> kinds{};
    const auto before = allocations.load();
    for (const auto policy : test::policies) {
        for (unsigned i = 0; i < 100; ++i) {
            const prefill::TileBinPacker packer({19, i % 2 == 0 ? 4u : 27u, policy});
            for (std::size_t j = 0; j < counts.size(); ++j) {
                counts[j] = static_cast<std::uint32_t>((j * 7 + i) % 250);
            }
            const auto result = packer.pack(counts, blocks, kinds);
            CHECK(result.status == prefill::Status::Ok);
            CHECK(result.placement(result.block_count - 1).has_value());
            CHECK(result.padding_waste() < 1.0 && result.thread_group_utilization() > 0.0);
            CHECK(packer.pack(counts, {}, {}).status == prefill::Status::InsufficientStorage);
        }
    }
    CHECK(allocations.load() == before);
}
