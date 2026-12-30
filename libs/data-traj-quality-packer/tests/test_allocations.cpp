#include "support.hpp"

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>

namespace allocation_test {

std::size_t calls = 0;

void* allocate(std::size_t size) {
    ++calls;
    if (void* ptr = std::malloc(size == 0 ? 1 : size)) return ptr;
    throw std::bad_alloc();
}

void* aligned_allocate(std::size_t size, std::align_val_t value) {
    const auto alignment = static_cast<std::size_t>(value);
    if (size == 0) size = 1;
    if (size > std::numeric_limits<std::size_t>::max() - alignment - sizeof(void*)) {
        throw std::bad_alloc();
    }
    auto space = size + alignment;
    auto* raw = allocation_test::allocate(space + sizeof(void*));
    void* ptr = static_cast<char*>(raw) + sizeof(void*);
    std::align(alignment, size, ptr, space);
    std::memcpy(static_cast<char*>(ptr) - sizeof(void*), &raw, sizeof(void*));
    return ptr;
}

void aligned_release(void* ptr) noexcept {
    if (!ptr) return;
    void* raw = nullptr;
    std::memcpy(&raw, static_cast<char*>(ptr) - sizeof(void*), sizeof(void*));
    std::free(raw);
}

struct Counter final : traj_packer::Sink {
    std::size_t good = 0;
    std::size_t bad = 0;
    std::size_t emitted = 0;

    void accepted(const traj_packer::Trajectory&, traj_packer::Score) override { ++good; }
    void rejected(const traj_packer::Trajectory&, traj_packer::Score) override { ++bad; }
    void packed(const traj_packer::PackedBin& bin) override { emitted += bin.documents.size(); }
};

} // namespace allocation_test

void* operator new(std::size_t n) { return allocation_test::allocate(n); }
void* operator new[](std::size_t n) { return allocation_test::allocate(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t n, std::align_val_t a) {
    return allocation_test::aligned_allocate(n, a);
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return allocation_test::aligned_allocate(n, a);
}
void operator delete(void* p, std::align_val_t) noexcept { allocation_test::aligned_release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { allocation_test::aligned_release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept {
    allocation_test::aligned_release(p);
}
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept {
    allocation_test::aligned_release(p);
}

int main() {
    const checks::Record full(4096);
    const checks::Record short_doc(16);
    const checks::Record middle(1057);
    const checks::Record invalid(9);
    allocation_test::Counter sink;
    const auto start = allocation_test::calls;
    traj_packer::Pipeline pipeline({{}, 256}, sink);
    const auto ready = allocation_test::calls;
    CHECK(ready > start);
    for (int i = 0; i < 256; ++i) pipeline.push(short_doc.view());
    for (int i = 0; i < 271; ++i) {
        pipeline.push(full.view());
        pipeline.push(invalid.view());
        pipeline.push(middle.view());
    }
    const auto result = pipeline.finish();
    CHECK(allocation_test::calls == ready);
    CHECK(sink.good == 798 && sink.bad == 271);
    CHECK(sink.emitted == result.accepted_count && sink.good == sink.emitted);
    return 0;
}
