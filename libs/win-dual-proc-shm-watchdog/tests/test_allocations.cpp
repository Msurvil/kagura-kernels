#include "test.hpp"

#include <array>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace test {

thread_local unsigned allocations = 0;

void* allocate(std::size_t size, std::size_t alignment = 0) {
    ++allocations;
    size = size == 0 ? 1 : size;
    void* result = nullptr;
    if (alignment == 0) {
        result = std::malloc(size);
    } else {
#ifdef _WIN32
        result = _aligned_malloc(size, alignment);
#else
        if (posix_memalign(&result, alignment, size) != 0) {
            result = nullptr;
        }
#endif
    }
    if (!result) {
        throw std::bad_alloc();
    }
    return result;
}

void release_aligned(void* pointer) noexcept {
#ifdef _WIN32
    _aligned_free(pointer);
#else
    std::free(pointer);
#endif
}

} // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return test::allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return test::allocate(n, static_cast<std::size_t>(a));
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::release_aligned(p); }

int main() {
    using shmipc::Status;
    const auto name = support::unique_name();
    shmipc::Endpoint parent(name, shmipc::Role::Parent);
    shmipc::Endpoint child(name, shmipc::Role::Child);
    CHECK(parent.wait_ready() == Status::Ok && child.wait_ready() == Status::Ok);
    std::array<std::byte, 257> data{};
    auto payload = std::span(data).first<256>();
    shmipc::MessageInfo info;
    test::allocations = 0;
    for (unsigned i = 0; i < 50000; ++i) {
        CHECK(parent.send(payload) == Status::Ok);
        CHECK(child.receive({}, info) == Status::BufferTooSmall);
        CHECK(child.receive(payload, info) == Status::Ok);
        CHECK(child.try_send(payload) == Status::Ok);
        CHECK(parent.try_receive(payload, info) == Status::Ok);
        CHECK(parent.try_receive(payload, info) == Status::Empty);
    }
    CHECK(parent.try_send(data) == Status::PayloadTooLarge);
    for (std::size_t i = 0; i < shmipc::RequestRing::capacity; ++i) {
        CHECK(parent.try_send({}) == Status::Ok);
    }
    CHECK(parent.try_send({}) == Status::Full);
    CHECK(parent.send({}, std::chrono::milliseconds(1)) == Status::TimedOut);
    CHECK(test::allocations == 0);
}
