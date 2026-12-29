#include "check.hpp"
#include "conf_depth/controller.hpp"

#include <array>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace probe {

std::size_t allocations = 0;

void* allocate(std::size_t bytes) {
    ++allocations;
    if (void* ptr = std::malloc(bytes == 0 ? 1 : bytes)) {
        return ptr;
    }
    throw std::bad_alloc{};
}

void* aligned(std::size_t bytes, std::align_val_t alignment) {
    ++allocations;
    const auto boundary = static_cast<std::size_t>(alignment);
    const auto size = bytes == 0 ? 1 : bytes;
#ifdef _WIN32
    void* ptr = _aligned_malloc(size, boundary);
#else
    if (size > std::numeric_limits<std::size_t>::max() - (boundary - 1)) {
        throw std::bad_alloc{};
    }
    void* ptr = std::aligned_alloc(boundary, ((size + boundary - 1) / boundary) * boundary);
#endif
    if (!ptr) {
        throw std::bad_alloc{};
    }
    return ptr;
}

void release(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

}  // namespace probe

void* operator new(std::size_t size) { return probe::allocate(size); }
void* operator new[](std::size_t size) { return probe::allocate(size); }
void* operator new(std::size_t size, std::align_val_t a) { return probe::aligned(size, a); }
void* operator new[](std::size_t size, std::align_val_t a) { return probe::aligned(size, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { probe::release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { probe::release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { probe::release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { probe::release(p); }

int main() {
    const auto initial = probe::allocations;
    ::operator delete(::operator new(16));
    CHECK(probe::allocations == initial + 1);

    conf_depth::Config config;
    config.k_min = 4;
    conf_depth::Controller controller(config);
    const auto before = probe::allocations;
    for (int block = 0; block < 2000; ++block) {
        controller.reset();
        const double p = 0.5 + (block % 50) * 0.01;
        const std::array top{p, (1 - p) * 0.5, (1 - p) * 0.25, 0.0};
        CHECK(!controller.step(std::span<const double>{}));
        for (int i = 0; i < 8; ++i) {
            const auto d = controller.step(top);
            CHECK(d);
            if (d->stop()) {
                break;
            }
        }
        CHECK(controller.observe(p, block % 3 != 0));
        CHECK(!controller.observe(-1.0, false));
    }
    CHECK(probe::allocations == before);
}
