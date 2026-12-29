#include "../support/mapping.hpp"
#include "mock.hpp"

#include <cstdlib>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;

void free_aligned(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
} // namespace

void* operator new(std::size_t bytes) {
    ++allocations;
    if (void* data = std::malloc(bytes ? bytes : 1)) {
        return data;
    }
    throw std::bad_alloc();
}

void* operator new(std::size_t bytes, std::align_val_t alignment) {
    ++allocations;
    const auto boundary = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    if (void* data = _aligned_malloc(bytes ? bytes : 1, boundary)) {
#else
    void* data = nullptr;
    if (::posix_memalign(&data, boundary, bytes ? bytes : 1) == 0) {
#endif
        return data;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void* operator new[](std::size_t bytes, std::align_val_t a) { return ::operator new(bytes, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

int main() {
    using namespace wsf;
    test::Pages pages(4);
    RegionRegistry registry(4);
    test::Mock mock;
    TargetedFlusher flusher(registry, {10, 20, 30, 1, 2}, mock.backend());
    const auto before = allocations;
    const auto hot = registry.add(pages[0], pages.page, RegionClass::HotComputePool, 0).value();
    const auto tier = registry.add(pages[1], pages.page, RegionClass::Tier2ExpertPool, 0).value();
    const auto file = registry.add(pages[2], pages.page, RegionClass::ColdMappedFile, 0).value();
    for (std::uint64_t epoch = 0; epoch < 40000; epoch += 4) {
        mock.calls = 0;
        const auto scratch = registry.add(pages[3], pages.page, RegionClass::ScratchArena, epoch).value();
        CHECK(registry.touch(hot, epoch) && registry.touch(tier, epoch));
        CHECK(flusher.poll(30, epoch).policy.decision == Decision::Idle);
        CHECK(flusher.prefetch(file, epoch).ok());
        CHECK(flusher.poll(15, epoch + 1).attempted == 1);
        CHECK(flusher.poll(0, epoch + 2).attempted == 2);
        CHECK(flusher.poll(0, epoch + 3).policy.decision == Decision::Cooldown);
        CHECK(registry.get(file)->last_access == epoch && registry.remove(scratch));
        CHECK(mock.calls == 4);
    }
    CHECK(allocations == before);

    using support::Mapping;
    Mapping view(Mapping::Kind::File, pages.page);
    Mapping arena(Mapping::Kind::Scratch, pages.page);
    RegionRegistry real(2);
    TargetedFlusher native(real, {10, 20, 30, 1, 1});
    const auto real_before = allocations;
    const auto mapped = real.add(view.data(), pages.page, RegionClass::ColdMappedFile, 0).value();
    CHECK(real.add(arena.data(), pages.page, RegionClass::ScratchArena, 0));
    view.data()[0] = std::byte{1};
    arena.data()[0] = std::byte{2};
    CHECK(host_free_bytes().has_value());
    const auto report = native.poll(0, 1);
    CHECK(report.attempted == 2 && report.file_bytes_processed == pages.page);
    CHECK(report.failed == 0 || report.last_error.status == Status::Unsupported);
    const auto hint = native.prefetch(mapped, 2);
    CHECK(hint.ok() || hint.status == Status::Unsupported);
    CHECK(allocations == real_before);
}
