// SPDX-License-Identifier: MIT
#include <ddr5/expert_slab.hpp>

#include "check.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

namespace {
using namespace ddr5;
constexpr auto maximum = std::numeric_limits<std::size_t>::max();
constexpr slab_options small{73, 37, huge_page_bytes, 64, page_policy::base_only, 1};

static_assert(!std::is_copy_constructible_v<expert_slab>);
static_assert(!std::is_move_constructible_v<expert_slab>);

void invalid_geometry() {
    for (auto spec : {slab_options{0, 1, maximum}, slab_options{1, 0, maximum},
                      slab_options{1, 1, maximum, 0}, slab_options{1, 1, maximum, 1},
                      slab_options{1, 1, maximum, 24}, slab_options{1, 1, maximum, huge_page_bytes},
                      slab_options{1, 1, maximum, 64, static_cast<page_policy>(42)}}) {
        expect_throw<std::invalid_argument>([&] { expert_slab slab(spec); });
    }
}

void overflow() {
    for (auto spec : {slab_options{maximum, 1, maximum},
                      slab_options{maximum / 2, 1, maximum},
                      slab_options{1, maximum, maximum},
                      slab_options{64, maximum / 64, maximum},
                      slab_options{1, maximum / 2 / (64 + sizeof(std::size_t)), maximum}}) {
        expect_throw<std::length_error>([&] { expert_slab slab(spec); });
    }
}

void hard_ceiling() {
    auto spec = small;
    const auto page = plan_slab(spec).base_page_bytes;
    spec.pages = page_policy::prefer_huge;
    spec.slot_count = page / 128;
    const auto plan = plan_slab(spec);
    CHECK(plan.stride == 128);
    CHECK(plan.minimum_bytes == 2 * page); // Free list spills onto the next page.
    CHECK(plan.preferred_bytes == huge_page_bytes);
    for (auto limit : {std::size_t{0}, page, page + spec.slot_count * sizeof(std::size_t),
                       plan.minimum_bytes - 1}) {
        spec.byte_ceiling = limit;
        expect_throw<std::length_error>([&] { expert_slab slab(spec); });
    }
    spec.byte_ceiling = plan.minimum_bytes;
    expert_slab exact(spec);
    CHECK(exact.backend() == page_backend::base);
    CHECK(exact.mapped_bytes() == spec.byte_ceiling);
    CHECK(exact.layout().preferred_bytes == spec.byte_ceiling);
    for (std::size_t i = 0; i < spec.slot_count; ++i) {
        CHECK(exact.try_allocate() != nullptr);
    }
    CHECK(exact.try_allocate() == nullptr);
    CHECK(exact.mapped_bytes() == spec.byte_ceiling);
}

void layout_model() {
    const auto page = plan_slab(small).base_page_bytes;
    const auto round = [](std::size_t bytes, std::size_t unit) {
        return ((bytes - 1) / unit + 1) * unit;
    };
    std::mt19937 rng(2026);
    for (int i = 0; i < 2048; ++i) {
        slab_options spec{1 + rng() % 65536, 1 + rng() % 511, 0};
        spec.alignment = i % 2 ? alignof(std::size_t) : page;
        const auto stride = round(spec.slot_bytes, spec.alignment);
        const auto total = stride * spec.slot_count + sizeof(std::size_t) * spec.slot_count;
        const auto minimum = round(total, page);
        const auto preferred = round(minimum, huge_page_bytes);
        spec.byte_ceiling = minimum - 1;
        expect_throw<std::length_error>([&] { (void)plan_slab(spec); });
        for (auto limit : {minimum, preferred, preferred + 1}) {
            spec.byte_ceiling = limit;
            const auto plan = plan_slab(spec);
            CHECK(plan.stride == stride && plan.minimum_bytes == minimum);
            CHECK(plan.preferred_bytes == (preferred <= limit ? preferred : minimum));
            CHECK(plan.preferred_bytes <= limit);
        }
        spec.pages = page_policy::base_only;
        CHECK(plan_slab(spec).preferred_bytes == minimum);
    }
}

void allocation_order() {
    expert_slab slab(small);
    CHECK(slab.capacity() == small.slot_count);
    CHECK(slab.slot_bytes() == small.slot_bytes);
    CHECK(slab.in_use() == 0);
    std::array<void*, small.slot_count> slots{};
    for (std::size_t i = 0; i < slots.size(); ++i) {
        auto* slot = static_cast<std::byte*>(slab.try_allocate());
        CHECK(slot && slab.owns(slot));
        CHECK(reinterpret_cast<std::uintptr_t>(slot) % small.alignment == 0);
        if (i != 0) {
            CHECK(slot == static_cast<std::byte*>(slots[0]) + i * slab.layout().stride);
        }
        slots[i] = slot;
        std::memset(slot, static_cast<int>(i), slab.slot_bytes());
        CHECK(slab.in_use() == i + 1);
    }
    CHECK(!slab.try_allocate());
    for (auto* slot : slots) {
        CHECK(slab.deallocate(slot));
    }
    CHECK(slab.in_use() == 0);
    for (std::size_t i = slots.size(); i-- > 0;) {
        auto* slot = static_cast<unsigned char*>(slab.try_allocate());
        CHECK(slot == slots[i]);
        CHECK(std::all_of(slot, slot + small.slot_bytes, [i](auto byte) { return byte == i; }));
    }
    for (auto* slot : slots) {
        CHECK(slab.deallocate(slot));
    }
}

void invalid_returns() {
    expert_slab slab(small), other(small);
    auto* slot = static_cast<std::byte*>(slab.try_allocate());
    auto* foreign = other.try_allocate();
    const auto stride = slab.layout().stride;
    for (void* bad : std::array<void*, 6>{nullptr, foreign, &slab, slot + 1,
                                         slot + small.slot_bytes, slot + small.slot_count * stride}) {
        CHECK(!slab.owns(bad));
        CHECK(!slab.deallocate(bad));
    }
    CHECK(slab.owns(slot + stride));
    CHECK(!slab.deallocate(slot + stride)); // Has never been allocated.
    CHECK(slab.in_use() == 1);
    CHECK(slab.deallocate(slot));
    CHECK(!slab.deallocate(slot));
    CHECK(slab.in_use() == 0);
    CHECK(slab.try_allocate() == slot);
    CHECK(slab.try_allocate() == slot + stride);
    CHECK(slab.deallocate(slot));
    CHECK(slab.deallocate(slot + stride));
    CHECK(other.deallocate(foreign));
}

void random_model() {
    expert_slab slab(small);
    std::vector<void*> free, live;
    for (std::size_t i = 0; i < slab.capacity(); ++i) {
        free.push_back(slab.try_allocate());
        CHECK(free.back());
    }
    for (auto* p : free) {
        CHECK(slab.deallocate(p));
    }
    std::mt19937 rng(472);
    for (int i = 0; i < 100000; ++i) {
        if (live.empty() || rng() % 2 == 0) {
            void* slot = slab.try_allocate();
            if (free.empty()) {
                CHECK(!slot);
            } else {
                CHECK(slot == free.back());
                free.pop_back();
                live.push_back(slot);
            }
        } else {
            const auto index = rng() % live.size();
            CHECK(slab.deallocate(live[index]));
            free.push_back(live[index]);
            live[index] = live.back();
            live.pop_back();
        }
        CHECK(slab.in_use() == live.size());
    }
    for (auto* p : live) {
        CHECK(slab.deallocate(p));
    }
    CHECK(slab.in_use() == 0);
}

void concurrent_access() {
    constexpr std::size_t count = 5;
    expert_slab slab({64, count, 65536, 64, page_policy::base_only});
    auto* base = static_cast<std::byte*>(slab.try_allocate());
    CHECK(slab.deallocate(base));
    std::array<std::atomic<bool>, count> busy{};
    {
        constexpr int workers = 8;
        std::barrier start(workers);
        std::array<std::jthread, workers> threads;
        for (int id = 0; id < workers; ++id) {
            threads[id] = std::jthread([&, id] {
                start.arrive_and_wait();
                for (int i = 0; i < 10000; ++i) {
                    auto* p = static_cast<std::byte*>(slab.try_allocate());
                    if (!p) {
                        std::this_thread::yield();
                        continue;
                    }
                    const auto index = static_cast<std::size_t>(p - base) / slab.layout().stride;
                    CHECK(index < count && !busy[index].exchange(true));
                    std::memset(p, id, slab.slot_bytes());
                    CHECK(slab.in_use() <= count);
                    CHECK(busy[index].exchange(false));
                    CHECK(slab.deallocate(p));
                }
            });
        }
    }
    CHECK(slab.in_use() == 0);
    for (std::size_t i = 0; i < count; ++i) {
        CHECK(slab.try_allocate());
    }
    CHECK(!slab.try_allocate());
}

} // namespace

int main(int argc, char** argv) {
    constexpr test_case cases[]{
        {"invalid_geometry", invalid_geometry}, {"overflow", overflow},
        {"hard_ceiling", hard_ceiling}, {"layout_model", layout_model},
        {"allocation_order", allocation_order},
        {"invalid_returns", invalid_returns}, {"random_model", random_model},
        {"concurrent_access", concurrent_access}};
    return run_case(argc, argv, cases);
}
