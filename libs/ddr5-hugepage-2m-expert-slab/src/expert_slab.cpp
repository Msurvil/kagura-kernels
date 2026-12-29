// SPDX-License-Identifier: MIT
#include <ddr5/expert_slab.hpp>

#include "platform.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <thread>

namespace ddr5 {
namespace {

constexpr auto max_mapping = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
constexpr auto occupied = std::numeric_limits<std::size_t>::max();

constexpr std::size_t round_up(std::size_t bytes, std::size_t alignment) {
    return (bytes + alignment - 1) & ~(alignment - 1);
}

std::size_t prefault(std::byte* data, std::size_t bytes, std::size_t page,
                     page_backend backend, std::size_t requested) {
    // Never split an eligible huge page across workers. A hint can fall back
    // independently on each fault, so still write once per native page.
    const auto unit = backend == page_backend::base ? page : huge_page_bytes;
    // Ordinary mappings need not start at a 2 MiB boundary.
    const auto prefix = reinterpret_cast<std::uintptr_t>(data) % unit;
    const auto units = 1 + (prefix + bytes - 1) / unit;
    constexpr std::size_t max_workers = 64;
    if (requested == 0) {
        const auto hardware = std::max(1u, std::thread::hardware_concurrency());
        requested = std::min<std::size_t>(hardware, 1 + (bytes - 1) / huge_page_bytes);
    }
    const auto workers = std::min({requested, units, max_workers});
    const auto touch = [=](std::size_t id) {
        const auto boundary = [=](std::size_t i) {
            const auto offset = i * (units / workers) + std::min(i, units % workers);
            return offset == 0 ? std::size_t{0} : std::min(bytes, offset * unit - prefix);
        };
        const auto end = boundary(id + 1);
        volatile std::byte* memory = data;
        for (auto offset = boundary(id); offset < end; offset += page) {
            memory[offset] = std::byte{};
        }
    };

    // The caller participates. On a thread creation failure the jthreads join
    // before construction unwinds and the backing mapping is released.
    std::array<std::jthread, max_workers - 1> helpers;
    for (std::size_t i = 1; i < workers; ++i) {
        helpers[i - 1] = std::jthread(touch, i);
    }
    touch(0);
    return workers;
}

} // namespace

slab_layout plan_slab(const slab_options& options) {
    const auto page = detail::base_page_size();
    if (options.slot_bytes == 0 || options.slot_count == 0 ||
        !std::has_single_bit(options.alignment) || options.alignment > page ||
        options.alignment < alignof(std::size_t) ||
        (options.pages != page_policy::prefer_huge && options.pages != page_policy::base_only)) {
        throw std::invalid_argument("invalid slab dimensions, alignment or page policy");
    }

    // Keeping each term within PTRDIFF_MAX also leaves headroom for rounding
    // in unsigned size_t. Test the combined per-slot cost before multiplying.
    if (options.slot_bytes > max_mapping) {
        throw std::length_error("slot size exceeds addressable range");
    }
    const auto stride = round_up(options.slot_bytes, options.alignment);
    const auto cost = stride + sizeof(std::size_t);
    const auto limit = std::min(options.byte_ceiling, max_mapping);
    if (options.slot_count > limit / cost) {
        throw std::length_error("slot storage and free list exceed byte ceiling");
    }
    const auto minimum = round_up(cost * options.slot_count, page);
    if (minimum > limit) {
        throw std::length_error("page rounding exceeds byte ceiling");
    }
    const auto huge = round_up(minimum, huge_page_bytes);
    const auto preferred = options.pages == page_policy::prefer_huge && huge <= limit
                               ? huge : minimum;
    return {stride, page, minimum, preferred};
}

expert_slab::expert_slab(const slab_options& options)
    : count_(options.slot_count),
      slot_bytes_(options.slot_bytes),
      layout_(plan_slab(options)),
      region_(layout_, options.pages),
      workers_(prefault(region_.data, region_.bytes, layout_.base_page_bytes,
                        region_.backend, options.prefault_threads)),
      next_(::new (region_.data + count_ * layout_.stride) std::size_t[count_]) {
    // The tail index count_ ends the list. Occupied slots have a distinct
    // sentinel, allowing duplicate returns to be rejected in constant time.
    for (std::size_t i = 0; i < count_; ++i) {
        next_[i] = i + 1;
    }
}

void* expert_slab::try_allocate() noexcept {
    const std::lock_guard lock(mutex_);
    if (head_ == count_) {
        return nullptr;
    }
    const auto index = head_;
    head_ = next_[index];
    next_[index] = occupied;
    ++used_;
    return region_.data + index * layout_.stride;
}

bool expert_slab::owns(const void* slot) const noexcept {
    const auto base = reinterpret_cast<std::uintptr_t>(region_.data);
    const auto address = reinterpret_cast<std::uintptr_t>(slot);
    const auto offset = address - base;
    return address >= base && offset < count_ * layout_.stride && offset % layout_.stride == 0;
}

bool expert_slab::deallocate(void* slot) noexcept {
    if (!owns(slot)) {
        return false;
    }
    const auto offset = reinterpret_cast<std::uintptr_t>(slot) -
                        reinterpret_cast<std::uintptr_t>(region_.data);
    const auto index = offset / layout_.stride;
    const std::lock_guard lock(mutex_);
    if (next_[index] != occupied) {
        return false;
    }
    next_[index] = head_;
    head_ = index;
    --used_;
    return true;
}

std::size_t expert_slab::in_use() const noexcept {
    const std::lock_guard lock(mutex_);
    return used_;
}

} // namespace ddr5
