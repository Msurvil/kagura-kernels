#include "moe/chunked_slot_planner.hpp"

#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t size) {
    ++allocations;
    if (auto* p = std::malloc(size == 0 ? 1 : size)) {
        return p;
    }
    throw std::bad_alloc{};
}

void* operator new[](std::size_t size) {
    return ::operator new(size);
}

void* operator new(std::size_t size, std::align_val_t align) {
    ++allocations;
    const auto alignment = static_cast<std::size_t>(align);
    size = size == 0 ? 1 : size;
#ifdef _WIN32
    void* p = _aligned_malloc(size, alignment);
#else
    if (size > SIZE_MAX - (alignment - 1)) {
        throw std::bad_alloc{};
    }
    void* p = std::aligned_alloc(alignment, (size + alignment - 1) / alignment * alignment);
#endif
    if (!p) {
        throw std::bad_alloc{};
    }
    return p;
}

void* operator new[](std::size_t size, std::align_val_t align) {
    return ::operator new(size, align);
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }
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
    using namespace moe;
    const auto before = allocations;
    std::array<Resident, 16> storage;
    DynamicCache cache(storage);
    if (!cache.seed(3, 7)) {
        return 1;
    }
    std::array<Slot, 64> core;
    core.fill(no_slot);
    core[0] = 0;
    std::array<std::uint8_t, 64> cpu{};
    cpu[1] = 1;
    Plan plan;
    Batch batch{8, 8};
    std::size_t waves = 0;
    for (unsigned iteration = 0; iteration < 10000; ++iteration) {
        const auto pool = iteration % 2 == 0 ? 64u : 12u;
        unsigned route = 0;
        for (auto& row : batch.expert_ids) {
            for (auto& id : row) {
                id = route++ % pool;
            }
        }
        if (plan_layer(batch, {core, cpu}, cache, plan) != Status::ok) {
            return 1;
        }
        for (std::size_t w = 0; w < plan.wave_count(); ++w) {
            if (plan.wave(w).empty()) {
                return 1;
            }
            ++waves;
        }
        cache.commit(plan);
    }
    return allocations == before && waves == 25000 ? 0 : 1;
}
