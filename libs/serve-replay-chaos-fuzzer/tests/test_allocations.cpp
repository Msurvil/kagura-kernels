#include "chaos/server.hpp"
#include "check.hpp"

#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>

namespace test {
std::size_t allocations = 0;

void* allocate(std::size_t size) {
    ++allocations;
    if (void* memory = std::malloc(size == 0 ? 1 : size)) {
        return memory;
    }
    throw std::bad_alloc{};
}

void* aligned(std::size_t size, std::align_val_t requested) {
    const auto alignment = static_cast<std::size_t>(requested);
    const auto limit = std::numeric_limits<std::size_t>::max() - sizeof(void*);
    if (alignment > limit || size > limit - alignment) {
        throw std::bad_alloc{};
    }
    auto space = size + alignment;
    void* raw = test::allocate(sizeof(void*) + space);
    void* memory = static_cast<char*>(raw) + sizeof(void*);
    std::align(alignment, size, memory, space);
    std::memcpy(static_cast<char*>(memory) - sizeof(void*), &raw, sizeof(raw));
    return memory;
}

void free_aligned(void* memory) noexcept {
    if (memory) {
        void* raw;
        std::memcpy(&raw, static_cast<char*>(memory) - sizeof(void*), sizeof(raw));
        std::free(raw);
    }
}
} // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t n, std::align_val_t a) { return test::aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return test::aligned(n, a); }
void operator delete(void* p, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::free_aligned(p); }

int main() {
    std::array<chaos::Event, 512> events{};
    const auto before = test::allocations;
    chaos::MockStreamingServer server(events.size());
    const auto baseline = test::allocations;
    CHECK(baseline > before);
    for (std::uint64_t seed = 0; seed < 8; ++seed) {
        const chaos::ChaosScenarioGenerator generator(seed, chaos::Arrivals::simultaneous);
        generator.fill(events);
        const auto report = server.replay(events);
        CHECK(report.ok() && report.peak_slots > 350);
        CHECK(!server.replay(events, {chaos::Fault::cross_client}).ok());
        CHECK(!server.replay(events, {chaos::Fault::page_leak}).ok());
        CHECK(server.replay(std::span(events).first(17)).ok());
        CHECK(test::allocations == baseline);
    }
}
