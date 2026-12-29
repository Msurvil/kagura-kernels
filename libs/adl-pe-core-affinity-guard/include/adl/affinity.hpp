// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace adl {

// A bit per logical CPU. The fixed storage also holds a large Linux affinity
// mask without allocating in a worker thread.
class cpu_mask {
public:
    static constexpr unsigned limit = 8192;

    constexpr cpu_mask() noexcept = default;
    constexpr cpu_mask(std::initializer_list<unsigned> cpus) {
        for (unsigned cpu : cpus) set(cpu);
    }

    constexpr void set(unsigned cpu, bool enabled = true) {
        if (cpu >= limit) throw std::out_of_range("CPU index exceeds mask limit");
        auto& word = words_[cpu / width];
        const auto bit = std::uintptr_t{1} << (cpu % width);
        if (enabled) word |= bit;
        else word &= ~bit;
    }

    [[nodiscard]] constexpr bool contains(unsigned cpu) const noexcept {
        return cpu < limit && ((words_[cpu / width] >> (cpu % width)) & 1u) != 0;
    }

    [[nodiscard]] constexpr bool empty() const noexcept {
        for (auto word : words_) {
            if (word != 0) return false;
        }
        return true;
    }

    [[nodiscard]] constexpr unsigned count() const noexcept {
        unsigned total = 0;
        for (auto word : words_) total += static_cast<unsigned>(std::popcount(word));
        return total;
    }

    friend constexpr bool operator==(const cpu_mask&, const cpu_mask&) noexcept = default;

    friend constexpr cpu_mask operator&(const cpu_mask& a, const cpu_mask& b) noexcept {
        cpu_mask result;
        for (std::size_t i = 0; i < a.words_.size(); ++i)
            result.words_[i] = a.words_[i] & b.words_[i];
        return result;
    }

private:
    static constexpr unsigned width = std::numeric_limits<std::uintptr_t>::digits;
    std::array<std::uintptr_t, limit / width> words_{};
};

// One entry per physical core. A score of zero is valid on Windows.
struct core {
    std::vector<unsigned> cpus;
    std::optional<unsigned> capacity;
};

enum class core_kind { unknown, performance, efficiency };

struct affinity_plan {
    cpu_mask workers;
    cpu_mask reserved;
    std::size_t reserved_cores = 0;
};

class topology {
public:
    // Also the injection point for synthetic topologies. Each logical CPU
    // must appear exactly once. Cores are ordered by lowest visible CPU ID.
    explicit topology(std::vector<core> cores);

    [[nodiscard]] std::span<const core> cores() const noexcept { return cores_; }
    [[nodiscard]] const cpu_mask& available() const noexcept { return available_; }
    [[nodiscard]] core_kind kind(std::size_t index) const;
    [[nodiscard]] std::size_t efficiency_cores() const noexcept { return efficiency_.size(); }
    [[nodiscard]] affinity_plan plan(std::size_t reserve_e_cores) const noexcept;

private:
    std::vector<core> cores_;
    cpu_mask available_;
    std::optional<unsigned> low_;
    std::optional<unsigned> high_;
    std::vector<std::size_t> efficiency_;
};

// Both snapshots reflect the calling thread's allowed CPUs. OS failures
// throw std::system_error. Build the topology before launching the pool.
[[nodiscard]] cpu_mask current_affinity();
[[nodiscard]] topology detect_topology();

// Construct, use and destroy on the same thread. Always check active() before
// doing work. restore() permits checking errors before the destructor runs.
class [[nodiscard]] affinity_guard {
public:
    explicit affinity_guard(const cpu_mask& requested) noexcept;
    ~affinity_guard() noexcept;
    affinity_guard(const affinity_guard&) = delete;
    affinity_guard& operator=(const affinity_guard&) = delete;
    affinity_guard(affinity_guard&&) = delete;
    affinity_guard& operator=(affinity_guard&&) = delete;

    [[nodiscard]] bool active() const noexcept { return active_; }
    [[nodiscard]] std::error_code error() const noexcept { return error_; }
    [[nodiscard]] std::error_code restore() noexcept;

private:
    cpu_mask previous_;
    std::error_code error_;
    bool active_ = false;
    bool changed_ = false;
};

} // namespace adl
