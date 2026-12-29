#include "nvme/plan.hpp"

#include <cstring>

namespace nvme {
namespace {
constexpr std::uint64_t round_down(std::uint64_t bytes) noexcept {
    return bytes - bytes % sector_bytes;
}

constexpr std::uint64_t ceil_div(std::uint64_t a, std::uint64_t b) noexcept {
    return a / b + (a % b != 0);
}
} // namespace

PlanError ReadPlanBuilder::build(std::span<const ReadSpan> requests, std::uint64_t source_bytes,
                                 Settings settings, ReadPlan& plan) const noexcept {
    // Only the active prefixes are accessible. Reuse the fixed arrays.
    plan.settings_ = {};
    plan.request_count_ = plan.entry_count_ = plan.run_count_ = 0;
    plan.command_count_ = plan.physical_bytes_ = 0;
    if (requests.size() > max_requests) return PlanError::too_many_requests;
    if (!settings.valid()) return PlanError::invalid_settings;
    if (gap_ % sector_bytes != 0) return PlanError::unaligned_gap;

    for (const auto& span : requests) {
        if (span.offset > source_bytes || span.length > source_bytes - span.offset)
            return PlanError::out_of_bounds;
        if (span.length && span.offset + span.length > round_down(source_bytes))
            return PlanError::incomplete_sector;
    }

    plan.settings_ = settings;
    plan.request_count_ = requests.size();
    for (std::size_t i = 0; i < requests.size(); ++i) {
        if (!requests[i].length) continue;
        auto pos = plan.entry_count_++;
        while (pos && requests[i].offset < plan.entries_[pos - 1].span.offset) {
            plan.entries_[pos] = plan.entries_[pos - 1];
            --pos;
        }
        plan.entries_[pos] = {requests[i], i};
    }

    plan.partition(settings.split_bytes, gap_);
    if (plan.command_count_ < settings.target_qd) plan.fill_queue();
    return PlanError::none;
}

void ReadPlan::partition(std::uint32_t width, std::uint64_t gap) noexcept {
    auto finish_run = [&](Run& run) {
        physical_bytes_ += run.end - run.begin;
        run.width = static_cast<std::uint32_t>(std::min<std::uint64_t>(run.end - run.begin, width));
        command_count_ += run.commands();
    };
    for (std::size_t i = 0; i < entry_count_; ++i) {
        const auto span = entries_[i].span;
        const auto begin = round_down(span.offset);
        const auto end = round_down(span.offset + span.length - 1) + sector_bytes;
        if (run_count_) {
            auto& prev = runs_[run_count_ - 1];
            // A gap only pays off if the next useful sector fits in this
            // command. Never emit a command consisting solely of padding.
            const auto used = (prev.end - prev.begin - 1) % width + 1;
            if (begin <= prev.end || (begin - prev.end <= gap && begin - prev.end < width - used)) {
                if (begin > prev.end) {
                    prev.largest_gap = std::max(prev.largest_gap, static_cast<std::uint32_t>(begin - prev.end));
                }
                prev.end = std::max(prev.end, end);
                prev.past_entry = i + 1;
                continue;
            }
            finish_run(prev);
        }
        runs_[run_count_++] = {begin, end, command_count_, i, i + 1, width, 0};
    }
    if (run_count_) finish_run(runs_[run_count_ - 1]);
}

void ReadPlan::fill_queue() noexcept {
    // Add one command at a time to the widest eligible run. With fewer
    // than 24 commands, rounding up to a sector still permits each extra
    // partition: the minimum full width is 32 sectors.
    static_assert(max_qd <= split_sizes.front() / sector_bytes);
    const auto original_count = command_count_;
    while (command_count_ < settings_.target_qd) {
        Run* chosen = nullptr;
        std::uint32_t next_width = 0;
        for (std::size_t i = 0; i < run_count_; ++i) {
            auto& run = runs_[i];
            if (run.width <= split_sizes.front() || (chosen && run.width <= chosen->width)) continue;
            const auto sectors = ceil_div((run.end - run.begin) / sector_bytes, run.commands() + 1);
            const auto width = std::max(split_sizes.front(), static_cast<std::uint32_t>(sectors * sector_bytes));
            // Keep every full command wider than any hole in the run.
            if (width <= run.largest_gap) continue;
            chosen = &run;
            next_width = width;
        }
        if (!chosen) break;
        chosen->width = next_width;
        ++command_count_;
    }
    if (command_count_ != original_count) {
        command_count_ = 0;
        for (std::size_t i = 0; i < run_count_; ++i) {
            runs_[i].first_command = command_count_;
            command_count_ += runs_[i].commands();
        }
    }
}

std::uint32_t ReadPlan::max_command_bytes() const noexcept {
    std::uint32_t longest = 0;
    for (std::size_t i = 0; i < run_count_; ++i) longest = std::max(longest, runs_[i].width);
    return longest;
}

const ReadPlan::Run* ReadPlan::find_run(std::uint64_t index) const noexcept {
    if (index >= command_count_) return nullptr;
    const auto past = std::upper_bound(runs_.begin(), runs_.begin() + run_count_, index,
        [](std::uint64_t id, const Run& run) { return id < run.first_command; });
    return &*(past - 1);
}

ReadCommand ReadPlan::make_command(const Run& run, std::uint64_t index) const noexcept {
    const auto offset = run.begin + (index - run.first_command) * run.width;
    return {offset, static_cast<std::uint32_t>(std::min<std::uint64_t>(run.end - offset, run.width))};
}

std::optional<ReadCommand> ReadPlan::command(std::uint64_t index) const noexcept {
    const auto* run = find_run(index);
    if (!run) return std::nullopt;
    return make_command(*run, index);
}

bool ReadPlan::accepts(std::span<const Buffer> outputs) const noexcept {
    if (outputs.size() != request_count_) return false;
    for (std::size_t i = 0; i < entry_count_; ++i) {
        if (outputs[entries_[i].original].size() < entries_[i].span.length) return false;
    }
    return true;
}

bool ReadPlan::scatter(std::uint64_t index, std::span<const std::byte> data,
                       std::span<const Buffer> outputs) const noexcept {
    const auto cmd = command(index);
    if (!cmd || data.size() != cmd->length || !accepts(outputs)) return false;
    return for_each_mapping(index, [&](Mapping m) {
        std::memcpy(outputs[m.request_index].data() + static_cast<std::size_t>(m.destination_offset),
                    data.data() + m.command_offset, m.length);
    });
}

} // namespace nvme
