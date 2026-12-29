#include "support.hpp"

#include <memory>
#include <new>

namespace {

std::size_t allocations = 0;

void* allocate_bytes(std::size_t size, std::size_t alignment) {
    ++allocations;
    if (size == 0) {
        size = 1;
    }
    const auto overhead = sizeof(void*) + alignment - 1;
    if (size > (std::numeric_limits<std::size_t>::max)() - overhead) {
        throw std::bad_alloc{};
    }
    auto* base = static_cast<std::byte*>(std::malloc(size + overhead));
    if (base == nullptr) {
        throw std::bad_alloc{};
    }
    void* start = base + sizeof(void*);
    auto room = size + alignment - 1;
    void* result = std::align(alignment, size, start, room);
    std::memcpy(static_cast<std::byte*>(result) - sizeof(base), &base, sizeof(base));
    return result;
}

void release_bytes(void* pointer) noexcept {
    if (pointer != nullptr) {
        std::byte* base{};
        std::memcpy(&base, static_cast<std::byte*>(pointer) - sizeof(base), sizeof(base));
        std::free(base);
    }
}

} // namespace

void* operator new(std::size_t n) { return ::allocate_bytes(n, __STDCPP_DEFAULT_NEW_ALIGNMENT__); }
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return ::allocate_bytes(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p) noexcept { ::release_bytes(p); }
void operator delete[](void* p) noexcept { ::release_bytes(p); }
void operator delete(void* p, std::size_t) noexcept { ::release_bytes(p); }
void operator delete[](void* p, std::size_t) noexcept { ::release_bytes(p); }
void operator delete(void* p, std::align_val_t) noexcept { ::release_bytes(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::release_bytes(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::release_bytes(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::release_bytes(p); }

int main() {
    using dvr::Status;
    const auto start = allocations;
    ::operator delete(::operator new(1));
    ::operator delete[](::operator new[](32, std::align_val_t{64}), std::align_val_t{64});
    CHECK(allocations == start + 2);
    const auto baseline = allocations;
    {
        test::Buffers<128, 7, 4> buffers;
        std::array<dvr::UndoEntry, 33> log{};
        constexpr std::array<dvr::ExpertId, 2> route{1, 0};
        dvr::SpecTransactionLedger ledger(buffers.storage(log), 64);
        for (std::size_t round = 0; round < 2'000; ++round) {
            CHECK(ledger.begin_round(round) == Status::ok);
            for (std::size_t i = 0; i < 8; ++i) {
                CHECK(ledger.append_step(round + i, route) == Status::ok);
            }
            CHECK(ledger.append_step(0, route) == Status::log_full);
            CHECK(ledger.commit(9) == Status::invalid_accepted_count);
            if (round % 3 == 0) {
                ledger.abort_all();
            } else {
                CHECK(ledger.commit(round % 9) == Status::ok);
            }
            test::check_idle(ledger);
        }
        test::check_state(ledger, 64, 128);
    }
    CHECK(allocations == baseline);
}
