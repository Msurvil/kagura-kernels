#include "support.hpp"

#include <atomic>
#include <limits>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

using namespace test;

namespace {

std::atomic<bool> watching{false};
std::atomic<std::size_t> allocations{0};

void* count(void* p) {
    if (!p) {
        throw std::bad_alloc{};
    }
    if (watching.load(std::memory_order_relaxed)) {
        allocations.fetch_add(1, std::memory_order_relaxed);
    }
    return p;
}

void aligned_release(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace

void* operator new(std::size_t n) { return count(std::malloc(n ? n : 1)); }
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new(std::size_t n, std::align_val_t alignment) {
    const auto a = static_cast<std::size_t>(alignment);
    n = n ? n : 1;
#ifdef _WIN32
    return count(_aligned_malloc(n, a));
#else
    if (n > std::numeric_limits<std::size_t>::max() - (a - 1)) {
        throw std::bad_alloc{};
    }
    return count(std::aligned_alloc(a, (n + a - 1) / a * a));
#endif
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }

static void measure(SplitReapIoEngine& io) {
    std::array<std::byte, 4096> fg{}, bg{}, extra{};
    allocations = 0;
    watching = true;
    for (std::size_t i = 0; i < 1024; ++i) {
        CHECK(!io.reap_foreground() && !io.reap_background());
        CHECK(io.submit(Lane::Foreground, 0, {}).status == SubmitStatus::InvalidRequest);
        auto a = io.submit(Lane::Foreground, i, fg);
        auto b = io.submit(Lane::Background, i % 2 == 0 ? i : 8192, bg);
        CHECK(io.submit(Lane::Background, 0, extra).status == SubmitStatus::QueueFull);
        expect(io, a, fg.size());
        expect(io, b, i % 2 == 0 ? bg.size() : 0);
    }
    watching = false;
    CHECK(allocations.load() == 0);
}

int main() {
    watching = true;
    ::operator delete(::operator new(1));
    watching = false;
    CHECK(allocations.load() == 1);
    const auto data = pattern(8192);
    TestFile file(data);
    {
        SplitReapIoEngine simulated(SimulatedDevice{data}, {1, 1});
        measure(simulated);
    }
    {
        SplitReapIoEngine native(file.path, {1, 1});
        measure(native);
    }
}
