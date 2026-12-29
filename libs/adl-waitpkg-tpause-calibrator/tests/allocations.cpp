#include <adl/waitpkg.hpp>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

std::atomic<std::size_t> allocations{};

void* allocate(std::size_t size, std::size_t alignment = 0) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    if (!size) {
        size = 1;
    }
    void* ptr = nullptr;
    if (!alignment) {
        ptr = std::malloc(size);
    } else {
#ifdef _WIN32
        ptr = _aligned_malloc(size, alignment);
#else
        if (size > SIZE_MAX - (alignment - 1)) {
            throw std::bad_alloc{};
        }
        ptr = std::aligned_alloc(alignment, (size + alignment - 1) / alignment * alignment);
#endif
    }
    if (!ptr) {
        throw std::bad_alloc{};
    }
    return ptr;
}

void free_aligned(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t alignment) {
    return allocate(n, static_cast<std::size_t>(alignment));
}
void* operator new[](std::size_t n, std::align_val_t alignment) {
    return allocate(n, static_cast<std::size_t>(alignment));
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::align_val_t) noexcept { free_aligned(ptr); }
void operator delete[](void* ptr, std::align_val_t) noexcept { free_aligned(ptr); }
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept { free_aligned(ptr); }
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept { free_aligned(ptr); }

int main() {
    using namespace adl::waitpkg;
    using namespace std::chrono_literals;

    const auto baseline = allocations.load();
    ::operator delete(::operator new(8));
    ::operator delete[](::operator new[](64, std::align_val_t{64}), std::align_val_t{64});
    if (allocations.load() != baseline + 2) {
        std::fputs("Allocation hooks did not fire\n", stderr);
        return EXIT_FAILURE;
    }

    for (const auto source : {time_source::automatic, time_source::steady}) {
        const calibrator cal{source};
        const auto before = allocations.load();
        for (const auto method : {strategy::c0_2, strategy::c0_1, strategy::pause,
                                  strategy::spin, strategy::yield}) {
            const auto tuned = cal.tune(1us, method);
            if (!tuned) {
                return EXIT_FAILURE;
            }
            for (int i = 0; i < 100; ++i) {
                const auto plan = cal.prepare(500ns + i * 1ns, method);
                if (!plan) {
                    return EXIT_FAILURE;
                }
                plan->wait();
                tuned->wait();
            }
        }
        if (allocations.load() != before) {
            std::fputs("Unexpected allocation while planning or waiting\n", stderr);
            return EXIT_FAILURE;
        }
    }
    return EXIT_SUCCESS;
}
