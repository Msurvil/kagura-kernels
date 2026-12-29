#include "support.hpp"

#include <atomic>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::atomic<bool> measuring{false};
std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t bytes, std::size_t alignment = 0) {
    if (measuring.load(std::memory_order_relaxed)) {
        allocations.fetch_add(1, std::memory_order_relaxed);
    }
    bytes = std::max<std::size_t>(1, bytes);
    void* ptr = nullptr;
    if (alignment == 0) {
        ptr = std::malloc(bytes);
    } else {
#ifdef _WIN32
        ptr = _aligned_malloc(bytes, alignment);
#else
        if (posix_memalign(&ptr, alignment, bytes) != 0) {
            ptr = nullptr;
        }
#endif
    }
    if (!ptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void release_aligned(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return allocate(n, static_cast<std::size_t>(a));
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::align_val_t) noexcept { release_aligned(ptr); }
void operator delete[](void* ptr, std::align_val_t) noexcept { release_aligned(ptr); }
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept { release_aligned(ptr); }
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept { release_aligned(ptr); }

using namespace test;

static StageResult signal(void*, const StageView&, StageCompletion done) {
    CHECK(done.finish());
    return StageResult::deferred;
}

static void measure(StreamingOverlapPipeline& pipe, std::size_t length) {
    allocations = 0;
    measuring = true;
    for (int i = 0; i < 64; ++i) {
        const auto a = pipe.try_submit(3, length - 3, signal);
        const auto b = pipe.try_submit(4096, length - 4096, discard);
        CHECK(pipe.wait_request(b).status == Status::ok);
        CHECK(pipe.wait_request(a).status == Status::ok);
    }
    measuring = false;
    CHECK(allocations == 0);
}

int main() {
    measuring = true;
    ::operator delete(::operator new(8));
    ::operator delete(::operator new(8, std::align_val_t{64}), std::align_val_t{64});
    measuring = false;
    CHECK(allocations == 2);

    const auto data = pattern(17 * min_chunk_size + 39);
    TempFile file(data);
    StreamingOverlapPipeline native(file.path, {8, min_chunk_size});
    StreamingOverlapPipeline memory(MemorySource{data}, {8, min_chunk_size});
    measure(memory, data.size());
    measure(native, data.size());
}
