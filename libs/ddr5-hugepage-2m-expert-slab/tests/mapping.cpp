// SPDX-License-Identifier: MIT
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <sys/mman.h>
#endif

#include <ddr5/expert_slab.hpp>

#include "check.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
using namespace ddr5;

void policy() {
    slab_options spec{huge_page_bytes, 2, 3 * huge_page_bytes};
    const auto plan = plan_slab(spec);
    CHECK(plan.preferred_bytes == 3 * huge_page_bytes);
    CHECK(plan.minimum_bytes == 2 * huge_page_bytes + plan.base_page_bytes);
    for (const auto mode : {page_policy::prefer_huge, page_policy::base_only}) {
        spec.pages = mode;
        spec.alignment = plan.base_page_bytes;
        expert_slab slab(spec);
        auto* first = static_cast<std::byte*>(slab.try_allocate());
        void* second = slab.try_allocate();
        CHECK(first && first + huge_page_bytes == second);
        CHECK(reinterpret_cast<std::uintptr_t>(first) % spec.alignment == 0);
        CHECK(slab.mapped_bytes() >= plan.minimum_bytes);
        CHECK(slab.mapped_bytes() <= spec.byte_ceiling);
        if (mode == page_policy::base_only) {
            CHECK(slab.backend() == page_backend::base);
            CHECK(slab.mapped_bytes() == plan.minimum_bytes);
        }
        if (slab.backend() == page_backend::explicit_huge) {
            CHECK(reinterpret_cast<std::uintptr_t>(first) % huge_page_bytes == 0);
            CHECK(slab.mapped_bytes() == plan.preferred_bytes);
        }
        CHECK(slab.deallocate(first));
        CHECK(slab.deallocate(second));
    }
}

void prefault() {
    // Exercise uneven partitions including the last partial 2 MiB region.
    slab_options spec{huge_page_bytes + 17, 4, 5 * huge_page_bytes};
    spec.byte_ceiling = plan_slab(spec).minimum_bytes;
    for (const auto mode : {page_policy::prefer_huge, page_policy::base_only}) {
        spec.pages = mode;
        spec.prefault_threads = 3;
        expert_slab slab(spec);
        CHECK(slab.mapped_bytes() == spec.byte_ceiling);
        CHECK(slab.prefault_threads() == 3);
        auto* first = static_cast<std::byte*>(slab.try_allocate());
        CHECK(first);
        const auto page = slab.layout().base_page_bytes;
#ifndef _WIN32
        // mincore checks residency without faulting in any missing pages.
        std::vector<unsigned char> residency(slab.mapped_bytes() / page);
        CHECK(::mincore(first, slab.mapped_bytes(), residency.data()) == 0);
        CHECK(std::all_of(residency.begin(), residency.end(), [](auto v) { return (v & 1) != 0; }));
#endif
        for (std::size_t i = 0; i < slab.capacity() * slab.layout().stride; i += page) {
            CHECK(first[i] == std::byte{});
        }
        CHECK(slab.deallocate(first));
    }
    expert_slab tiny({1, 1, 65536, 64, page_policy::base_only,
                      std::numeric_limits<std::size_t>::max()});
    CHECK(tiny.prefault_threads() == 1);
    void* slot = tiny.try_allocate();
    CHECK(slot && !tiny.try_allocate());
    CHECK(tiny.deallocate(slot));
}

void release() {
    for (int i = 0; i < 16; ++i) {
        std::uintptr_t base{};
        std::size_t bytes{}, page{};
        {
            const auto mode = i % 2 ? page_policy::prefer_huge : page_policy::base_only;
            expert_slab slab({128, 8000, huge_page_bytes, 64, mode, 1});
            auto* first = slab.try_allocate();
            CHECK(first);
            base = reinterpret_cast<std::uintptr_t>(first);
            bytes = slab.mapped_bytes();
            page = slab.layout().base_page_bytes;
            if (i % 4 < 2) {
                CHECK(slab.deallocate(first));
            } // Other iterations deliberately destroy the pool with a live slot.
        }
        for (std::size_t offset = 0; offset < bytes; offset += page) {
            auto* address = reinterpret_cast<void*>(base + offset);
#ifdef _WIN32
            MEMORY_BASIC_INFORMATION info{};
            CHECK(::VirtualQuery(address, &info, sizeof(info)) == sizeof(info));
            CHECK(info.State == MEM_FREE);
#else
            unsigned char resident{};
            CHECK(::mincore(address, page, &resident) == -1);
            CHECK(errno == ENOMEM);
#endif
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    constexpr test_case cases[]{
        {"policy", policy}, {"prefault", prefault}, {"release", release}};
    return run_case(argc, argv, cases);
}
