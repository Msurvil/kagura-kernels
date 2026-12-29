#include "support.hpp"

#include <array>
#include <limits>
#include <new>

#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace {

std::size_t calls = 0;

void* allocate_bytes(std::size_t bytes) {
    ++calls;
    if (void* p = std::malloc(bytes == 0 ? 1 : bytes)) {
        return p;
    }
    throw std::bad_alloc();
}

void* allocate_aligned(std::size_t bytes, std::align_val_t alignment) {
    ++calls;
    const auto a = static_cast<std::size_t>(alignment);
    const auto n = bytes == 0 ? 1 : bytes;
    if (n > std::numeric_limits<std::size_t>::max() - (a - 1)) {
        throw std::bad_alloc();
    }
#if defined(_MSC_VER)
    void* p = _aligned_malloc(n, a);
#else
    void* p = std::aligned_alloc(a, (n + a - 1) / a * a);
#endif
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void free_aligned(void* p) noexcept {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace

void* operator new(std::size_t n) { return ::allocate_bytes(n); }
void* operator new[](std::size_t n) { return ::allocate_bytes(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t n, std::align_val_t a) { return ::allocate_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::allocate_aligned(n, a); }
void operator delete(void* p, std::align_val_t) noexcept { ::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::free_aligned(p); }

int main() {
    using namespace test;
    const auto initial = calls;
    ring r(37, 513, format::fp32, 32);
    const token t(r.row_bytes(), 47);
    const auto before = calls;
    CHECK(before > initial);
    std::array<std::size_t, 32> slots{};
    for (std::size_t round = 0; round < 500; ++round) {
        CHECK(r.append(t.view()) == status::ok);
        CHECK(r.begin_draft() == status::ok);
        for (std::size_t i = 0; i < slots.size(); ++i) {
            slots[i ^ 1U] = r.next_slot();
            CHECK(r.append(t.view()) == status::ok);
        }
        CHECK(r.append(t.view()) == status::draft_full);
        CHECK(r.pos_of_slot(slots[0]).has_value());
        CHECK(r.row(slots[1]).key.size() == r.row_bytes());
        if (round % 2 == 0) {
            const std::array invalid{slots[0], slots[0]};
            CHECK(r.compact_accepted_branch(invalid) == status::duplicate_slot);
            CHECK(r.compact_accepted_branch(std::span(slots).first(round % 33))
                  == status::ok);
        } else {
            CHECK(r.rollback(round % 33) == status::ok);
        }
    }
    CHECK(calls == before);
}
