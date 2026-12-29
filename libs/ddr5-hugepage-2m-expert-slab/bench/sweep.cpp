// SPDX-License-Identifier: MIT
#include <ddr5/expert_slab.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <new>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace ddr5;
using timer = std::chrono::steady_clock;
constexpr std::size_t mib = 1024 * 1024;
constexpr std::size_t slot_bytes = 4096;
constexpr std::size_t count = 512 * mib / slot_bytes;
constexpr std::size_t sweeps = 4;
constexpr std::size_t samples = 9;

struct node {
    node* volatile next;
};

const char* label(page_backend backend) {
    switch (backend) {
    case page_backend::explicit_huge: return "explicit-2MiB";
    case page_backend::transparent_hint: return "THP-hint";
    case page_backend::base: return "base";
    }
    throw std::logic_error("unknown page backend");
}

// A merged VMA with zero huge pages also proves the slab contains none.
// A positive count can only be attributed to an exact match.
std::optional<std::size_t> huge_bytes(const expert_slab& slab, const void* base) {
    if (slab.backend() == page_backend::explicit_huge) {
        return slab.mapped_bytes();
    }
#ifdef __linux__
    const auto begin = reinterpret_cast<std::uintptr_t>(base);
    std::ifstream smaps("/proc/self/smaps");
    const auto limit = begin + slab.mapped_bytes();
    std::uintptr_t start{}, end{};
    std::string line;
    while (std::getline(smaps, line)) {
        constexpr std::string_view field = "AnonHugePages:";
        if (line.starts_with(field) && start <= begin && end >= limit) {
            std::istringstream value(line.substr(field.size()));
            std::size_t kib{};
            if (value >> kib && (kib == 0 || (start == begin && end == limit))) {
                return kib * 1024;
            }
            return std::nullopt;
        }
        if (line.find('-') < line.find(' ')) {
            std::istringstream header(line);
            char dash{};
            if (!(header >> std::hex >> start >> dash >> end) || dash != '-') {
                return std::nullopt;
            }
        }
    }
    return std::nullopt;
#else
    (void)base;
    return 0;
#endif
}

node* walk(node* current, std::size_t steps) {
    while (steps-- > 0) {
        current = current->next;
    }
    return current;
}

void run(page_policy policy) {
    const slab_options options{slot_bytes, count, 514 * mib, slot_bytes, policy};
    expert_slab slab(options);
    std::mt19937 rng(20261229);
    std::vector<void*> slots(count);
    std::vector<node*> order(count);
    for (std::size_t i = 0; i < count; ++i) {
        slots[i] = slab.try_allocate();
        if (!slots[i]) {
            throw std::runtime_error("premature exhaustion");
        }
        // Vary the cache line to avoid hammering a single L1 cache set.
        const auto offset = (rng() % (slot_bytes / 64)) * 64;
        order[i] = ::new (static_cast<std::byte*>(slots[i]) + offset) node{};
    }
    if (slab.try_allocate() || slab.mapped_bytes() > options.byte_ceiling) {
        throw std::runtime_error("slab limit violated");
    }
    std::shuffle(order.begin(), order.end(), rng);
    for (std::size_t i = 0; i < count; ++i) {
        order[i]->next = order[(i + 1) % count];
    }
    auto* cursor = walk(order.front(), 3 * count);
    std::array<double, samples> timings{};
    for (double& ns : timings) {
        const auto start = timer::now();
        cursor = walk(cursor, sweeps * count);
        const auto end = timer::now();
        if (cursor != order.front()) {
            throw std::runtime_error("broken slot cycle");
        }
        ns = std::chrono::duration<double, std::nano>(end - start).count() / (sweeps * count);
    }
    const auto huge = huge_bytes(slab, slots.front());
    std::sort(timings.begin(), timings.end());
    for (void* slot : slots) {
        if (!slab.deallocate(slot)) {
            throw std::runtime_error("slot return failed");
        }
    }
    if (slab.in_use() != 0) {
        throw std::runtime_error("outstanding slots");
    }
    std::cout << (policy == page_policy::base_only ? "base_only" : "prefer_huge")
              << " backend=" << label(slab.backend())
              << " native_page=" << slab.layout().base_page_bytes
              << " workers=" << slab.prefault_threads()
              << " mapped_MiB=" << slab.mapped_bytes() / mib << " huge_MiB=";
    if (huge) {
        std::cout << static_cast<double>(*huge) / mib;
    } else {
        std::cout << "unknown";
    }
    std::cout << std::fixed << std::setprecision(2)
              << " median_ns/load=" << timings[samples / 2]
              << " min_ns/load=" << timings.front() << '\n';
}
} // namespace

int main() try {
    std::cout << "512 MiB random dependent loads, " << count << " x " << slot_bytes
              << " B slots, " << samples << " samples x " << sweeps << " sweeps\n";
    run(ddr5::page_policy::base_only);
    run(ddr5::page_policy::prefer_huge);
} catch (const std::exception& error) {
    std::cerr << "benchmark failed: " << error.what() << '\n';
    return 1;
}
