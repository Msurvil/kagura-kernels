#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <malloc.h>
#endif

#include "check.hpp"

#include <new>

namespace {

std::size_t allocations = 0;

void* allocate_bytes(std::size_t size, std::size_t alignment = 0) {
    ++allocations;
    size = size == 0 ? 1 : size;
    void* ptr = nullptr;
    if (alignment == 0) {
        ptr = std::malloc(size);
    } else {
#ifdef _WIN32
        ptr = _aligned_malloc(size, alignment);
#else
        const auto extra = alignment - 1;
        if (size <= (std::numeric_limits<std::size_t>::max)() - extra) {
            ptr = std::aligned_alloc(alignment, (size + extra) & ~extra);
        }
#endif
    }
    if (ptr == nullptr) {
        throw std::bad_alloc{};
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
    using namespace draft_batch;
    const auto before_probe = allocations;
    ::operator delete(::operator new(1));
    CHECK(allocations == before_probe + 1);

    std::array<Token, max_depth> tokens{};
    std::array<std::uint16_t, max_depth> forecast{9800, 9500, 9100, 8500, 7700, 6100, 5000, 1200};
    std::array<Request, max_requests> requests{};
    for (std::size_t i = 0; i < max_requests; ++i) {
        requests[i] = Request{static_cast<SequenceId>(i), 0, tokens, true, 1, forecast,
                              static_cast<std::uint16_t>(i + 1)};
    }
    std::array<std::uint8_t, max_slots> flags{};
    std::array<Verdict, max_requests> out{};
    flags.fill(1);
    const auto baseline = allocations;
    VerificationBatch batch;
    for (std::size_t limit = max_requests; limit <= max_slots; ++limit) {
        CHECK(batch.pack(requests, limit) == Status::ok);
        CHECK(batch.size() == limit);
        CHECK(batch.unpack_verdicts(std::span{flags}.first(batch.padded_size()), out) == Status::ok);
        CHECK(out.back().next_pos == out.back().committed_count);
    }
    for (auto& request : requests) {
        request.prefix_bps = {};
        request.priority = 1;
    }
    CHECK(batch.pack(requests, 313) == Status::ok);
    CHECK(batch.unpack_verdicts(std::span{flags}.first(batch.size()), out) == Status::ok);
    CHECK(out.back().committed_count == 4);
    CHECK(batch.pack({}, 0) == Status::invalid_request_count);
    CHECK(batch.unpack_verdicts({}, out) == Status::invalid_flag_count);
    CHECK(allocations == baseline);
}
