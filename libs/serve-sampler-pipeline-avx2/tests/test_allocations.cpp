#include "check.hpp"

#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

std::size_t calls = 0;

void* allocate_bytes(std::size_t n, std::size_t alignment = 0) {
    ++calls;
    n = n ? n : 1;
    void* ptr = nullptr;
    if (alignment == 0) {
        ptr = std::malloc(n);
    } else {
#ifdef _WIN32
        ptr = _aligned_malloc(n, alignment);
#else
        if (posix_memalign(&ptr, alignment, n) != 0) {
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

void* operator new(std::size_t n) { return ::allocate_bytes(n); }
void* operator new[](std::size_t n) { return ::allocate_bytes(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return ::allocate_bytes(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return ::allocate_bytes(n, static_cast<std::size_t>(a));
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
    using namespace serve_sampler;
    test::each_mode([](Backend backend, Math math) {
        constexpr std::size_t n = 152064;
        std::vector<float> logits(n);
        for (std::size_t i = 0; i < n; ++i) {
            logits[i] = static_cast<float>((i * 313) % 8191) * 0.001f;
        }
        const TokenId history[]{7, 0, 7, 758, 4893, 147011, 7};
        const auto before = calls;
        SamplerPipeline pipeline(n, backend, math);
        CHECK(calls > before);
        const auto allocated = calls;
        Parameters p;
        p.repetition_penalty = 1.125f;
        p.frequency_penalty = 0.1f;
        p.presence_penalty = 0.25f;
        p.temperature = 0.75f;
        p.top_k = 64;
        p.top_p = 0.95;
        p.min_p = 0.05;
        for (int i = 0; i < 8; ++i) {
            CHECK(pipeline.sample(logits, p, i, history).status == Status::ok);
        }
        p.top_k = 0;
        CHECK(pipeline.sample(logits, p, 1, history).status == Status::ok);
        CHECK(pipeline.sample(logits, {}, 1).status == Status::ok);
        p.temperature = 0;
        CHECK(pipeline.sample(logits, p, 1, history).status == Status::ok);
        CHECK(pipeline.sample({}, p, 1).status == Status::invalid_size);
        CHECK(calls == allocated);
    });
}
