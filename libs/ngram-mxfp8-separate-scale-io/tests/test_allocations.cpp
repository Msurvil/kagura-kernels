#include "ngram/reader.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <array>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

bool counting = false;
std::size_t allocations = 0;

void* counted(void* p) {
    if (!p) {
        throw std::bad_alloc();
    }
    if (counting) {
        ++allocations;
    }
    return p;
}

} // namespace

void* operator new(std::size_t n) { return counted(std::malloc(n ? n : 1)); }
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t n, std::align_val_t alignment) {
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    return counted(_aligned_malloc(n ? n : 1, a));
#else
    if (n > SIZE_MAX - (a - 1)) {
        throw std::bad_alloc();
    }
    return counted(std::aligned_alloc(a, n ? (n + a - 1) / a * a : a));
#endif
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    using namespace ngram;
    const TableData table(2048, 96);
    MemoryBlockFile codes(table.codes), scales(table.scales);
    const std::array scale_crc{crc32(std::span(table.scales).first(4096)),
                               crc32(std::span(table.scales).last(4096))};
    std::array<RowId, 128> ids{};
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i] = i % 4 ? (i * 557) % 2048 : 42;
    }
    CoalescedReadPlanner planner(table.layout, ids.size());
    TableIoReader reader(table.layout, {codes}, {scales, scale_crc}, ids.size(), table.codes.size());
    std::vector<Byte> raw_codes(ids.size() * 96), raw_scales(ids.size() * 3);
    std::vector<float> decoded(ids.size() * 96);

    counting = true;
    for (std::size_t iteration = 0; iteration < 64; ++iteration) {
        const auto batch = iteration % 2 ? ids.size() : iteration;
        const auto& plan = planner.plan(std::span(ids).first(batch), iteration * 256);
        reader.read_raw(plan, raw_codes, raw_scales);
        reader.read_decoded(plan, decoded);
        std::rotate(ids.begin(), ids.begin() + 1, ids.end());
    }
    counting = false;
    check(allocations == 0);
}
