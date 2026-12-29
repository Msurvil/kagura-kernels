#include "file_fixture.hpp"

#include <atomic>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

using namespace test;

namespace {
std::atomic<std::size_t> allocations{};
}

void* operator new(std::size_t size) {
    ++allocations;
    if (void* ptr = std::malloc(size ? size : 1)) return ptr;
    throw std::bad_alloc();
}

void* operator new(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    auto align = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    if (void* ptr = _aligned_malloc(size ? size : 1, align)) return ptr;
#else
    void* ptr{};
    if (posix_memalign(&ptr, align, size ? size : 1) == 0) return ptr;
#endif
    throw std::bad_alloc();
}

void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }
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
    constexpr auto source = pattern<256>();
    Mock mock({3, 64}, source);
    auto& io = mock.io;
    Ticket useful, aborted;
    Completion result;
    std::array<std::byte, 64> bytes{};
    const auto before = allocations.load();
    for (std::uint64_t gen = 0; gen < 10000; ++gen) {
        CHECK(io.submit({1, gen, 55, 64}, &useful) == Submit::accepted);
        CHECK(io.submit({2, gen, 88, 64}, &aborted) == Submit::accepted);
        mock.dispatch();
        CHECK(io.submit({3, gen, 20, 64}) == Submit::accepted);
        CHECK(mock.post(useful) && mock.drain() == 1);
        CHECK(io.try_receive(bytes, result) == Receive::ready);
        CHECK(io.advance_generation(gen + 1));
        mock.dispatch();
        CHECK(mock.post(aborted) && mock.drain() == 1);
        balanced(io.statistics(), 3);
    }
    CHECK(allocations.load() == before);

    File file;
    Prefetcher native({8, 64}, file.path);
    auto read_one = [&](std::uint64_t gen) {
        CHECK(native.submit({9, gen, 0, 64}) == Submit::accepted);
        eventually([&] { return native.try_receive(bytes, result) == Receive::ready; });
        CHECK(!result.error && result.bytes == 64);
    };
    read_one(0);
    const auto native_before = allocations.load();
    for (std::uint64_t gen = 0; gen < 128; ++gen) {
        read_one(gen);
        for (std::uint32_t i = 0; i < 8; ++i)
            CHECK(native.submit({i, gen, i, 64}) == Submit::accepted);
        CHECK(native.advance_generation(gen + 1));
        eventually([&] { return native.statistics().available == 8; });
    }
    CHECK(allocations.load() == native_before);
}
