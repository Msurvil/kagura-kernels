#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace nvme {

inline constexpr std::uint32_t kib = 1024;
inline constexpr std::uint32_t sector_bytes = 4 * kib;
inline constexpr std::size_t max_requests = 32;
inline constexpr unsigned min_qd = 8;
inline constexpr unsigned max_qd = 24;
inline constexpr std::array<std::uint32_t, 4> split_sizes{
    128 * kib, 256 * kib, 512 * kib, 1024 * kib};

struct Settings {
    unsigned target_qd = 16;
    std::uint32_t split_bytes = 256 * kib;
    constexpr bool operator==(const Settings&) const = default;

    [[nodiscard]] constexpr bool valid() const noexcept {
        return target_qd >= min_qd && target_qd <= max_qd &&
               std::find(split_sizes.begin(), split_sizes.end(), split_bytes) != split_sizes.end();
    }
};

struct ReadSpan {
    std::uint64_t offset;
    std::uint64_t length;
};

struct ReadCommand {
    std::uint64_t offset;
    std::uint32_t length;
};

struct Mapping {
    std::size_t request_index;
    std::uint64_t destination_offset;
    std::uint32_t command_offset;
    std::uint32_t length;
};

enum class PlanError {
    none, too_many_requests, invalid_settings, unaligned_gap, out_of_bounds, incomplete_sector
};

using Buffer = std::span<std::byte>;

class ReadPlan {
public:
    [[nodiscard]] Settings settings() const noexcept { return settings_; }
    [[nodiscard]] std::size_t request_count() const noexcept { return request_count_; }
    [[nodiscard]] std::uint64_t command_count() const noexcept { return command_count_; }
    [[nodiscard]] std::uint64_t physical_bytes() const noexcept { return physical_bytes_; }
    [[nodiscard]] std::uint32_t max_command_bytes() const noexcept;
    [[nodiscard]] std::optional<ReadCommand> command(std::uint64_t index) const noexcept;

    // Each intersection refers to the original input index, including duplicates.
    template<class Visitor>
    bool for_each_mapping(std::uint64_t index, Visitor&& visit) const {
        const auto* run = find_run(index);
        if (!run) return false;
        const auto cmd = make_command(*run, index);
        for (auto i = run->first_entry; i < run->past_entry; ++i) {
            const auto& entry = entries_[i];
            const auto first = std::max(entry.span.offset, cmd.offset);
            const auto end = std::min(entry.span.offset + entry.span.length, cmd.offset + cmd.length);
            if (first < end) {
                visit(Mapping{entry.original, first - entry.span.offset,
                              static_cast<std::uint32_t>(first - cmd.offset),
                              static_cast<std::uint32_t>(end - first)});
            }
        }
        return true;
    }

    [[nodiscard]] bool accepts(std::span<const Buffer> outputs) const noexcept;
    // Buffers must be disjoint from each other and from the completed read.
    [[nodiscard]] bool scatter(std::uint64_t index, std::span<const std::byte> data,
                               std::span<const Buffer> outputs) const noexcept;

private:
    friend class ReadPlanBuilder;
    friend class NvmeModel;
    struct Entry {
        ReadSpan span;
        std::size_t original;
    };
    struct Run {
        std::uint64_t begin, end, first_command;
        std::size_t first_entry, past_entry;
        std::uint32_t width, largest_gap;

        std::uint64_t commands() const noexcept { return (end - begin - 1) / width + 1; }
    };

    void partition(std::uint32_t width, std::uint64_t gap) noexcept;
    void fill_queue() noexcept;
    const Run* find_run(std::uint64_t index) const noexcept;
    ReadCommand make_command(const Run& run, std::uint64_t index) const noexcept;

    std::array<Entry, max_requests> entries_{};
    std::array<Run, max_requests> runs_{};
    Settings settings_{};
    std::size_t request_count_ = 0, entry_count_ = 0, run_count_ = 0;
    std::uint64_t command_count_ = 0, physical_bytes_ = 0;
};

class ReadPlanBuilder {
public:
    explicit constexpr ReadPlanBuilder(std::uint64_t merge_gap_bytes = 0) noexcept
        : gap_(merge_gap_bytes) {}

    // On failure the destination is empty. Zero-length spans keep their buffer index.
    [[nodiscard]] PlanError build(std::span<const ReadSpan> requests, std::uint64_t source_bytes,
                                  Settings settings, ReadPlan& plan) const noexcept;
private:
    std::uint64_t gap_;
};

} // namespace nvme
