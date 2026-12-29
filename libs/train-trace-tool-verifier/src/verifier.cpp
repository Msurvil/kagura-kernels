#include <train_trace/verifier.hpp>

#include "arguments.hpp"

#include <functional>

namespace train_trace {
namespace {

bool blank(std::string_view text) noexcept {
    return text.find_first_not_of(" \t\n\r\f\v") == std::string_view::npos;
}

struct Entry {
    std::size_t call = no_position;
    bool matched = false;
};

// Keep IDs across turns, including completed calls. A full table changes only
// the lookup cost. Uncached entries can be reconstructed from the input prefix.
class Ledger {
    std::span<const Step> steps_;
    std::array<Entry, 64> table_{};
    Entry overflow_;

public:
    explicit Ledger(std::span<const Step> steps) noexcept : steps_(steps) {}

    Entry& lookup(std::string_view id, std::size_t end) noexcept {
        auto index = std::hash<std::string_view>{}(id) % table_.size();
        for (std::size_t probe = 0; probe < table_.size(); ++probe) {
            auto& slot = table_[index];
            if (slot.call == no_position || steps_[slot.call].id == id) return slot;
            index = (index + 1) % table_.size();
        }
        overflow_ = {};
        for (std::size_t i = 0; i < end; ++i) {
            const Step& step = steps_[i];
            if (step.id != id) continue;
            if (step.role == Role::tool_call && overflow_.call == no_position)
                overflow_.call = i;
            if (step.role == Role::tool_result && overflow_.call != no_position)
                overflow_.matched = true;
        }
        return overflow_;
    }
};

enum class Phase { preamble, in_turn, answered };

class Verifier {
    std::span<const Step> steps_;
    const Options& options_;
    std::span<Diagnostic> output_;
    Ledger ledger_;
    Report report_{};
    Phase phase_ = Phase::preamble;
    std::size_t block_begin_ = 0;
    std::size_t pending_ = 0;
    std::size_t complete_ = 0;
    bool corrupt_ = false;

    void issue(Code code, std::size_t step, std::size_t byte = no_position) noexcept {
        ++report_.issues.values[static_cast<std::size_t>(code)];
        ++report_.issue_count;
        if (report_.written < output_.size())
            output_[report_.written++] = {code, step, byte};
    }

    void error(Code code, std::size_t step, std::size_t byte = no_position) noexcept {
        corrupt_ = true;
        issue(code, step, byte);
    }

    void check_call(std::size_t i, const Step& step) noexcept {
        const bool has_id = !blank(step.id);
        if (blank(step.tool) || !has_id) error(Code::INVALID_STEP, i);
        if (has_id) {
            auto& entry = ledger_.lookup(step.id, i);
            if (entry.call != no_position) {
                error(Code::DUPLICATE_CALL, i);
            } else {
                entry.call = i;
                ++pending_;
            }
        }

        const ToolSchema* schema = nullptr;
        for (const auto& candidate : options_.schemas) {
            if (candidate.name == step.tool) {
                schema = &candidate;
                break;
            }
        }
        const auto check = detail::check_arguments(step.arguments, schema);
        if (check.code != Code::count) error(check.code, i, check.byte);
        if (!schema && options_.reject_unknown_tools && check.code != Code::SCHEMA_MISMATCH)
            error(Code::SCHEMA_MISMATCH, i);
    }

    void check_result(std::size_t i, const Step& step) noexcept {
        if (blank(step.id)) {
            error(Code::INVALID_STEP, i);
            error(Code::STRAY_RESULT, i);
            return;
        }
        auto& entry = ledger_.lookup(step.id, i);
        if (entry.call == no_position || entry.call < block_begin_ || entry.matched) {
            error(Code::STRAY_RESULT, i);
            return;
        }
        entry.matched = true;
        --pending_;
    }

    // No result may reach back across a conversation boundary.
    void close_block(std::size_t end, bool incomplete_tail) noexcept {
        if (pending_ != 0) {
            if (!incomplete_tail) corrupt_ = true;
            for (std::size_t i = block_begin_; i < end; ++i) {
                if (steps_[i].role != Role::tool_call || blank(steps_[i].id)) continue;
                const auto& entry = ledger_.lookup(steps_[i].id, end);
                if (entry.call == i && !entry.matched) issue(Code::ORPHAN_CALL, i);
            }
            pending_ = 0;
        }
        block_begin_ = end + 1;
    }

    void visit(std::size_t i) noexcept {
        const Step& step = steps_[i];
        if (i != 0) {
            const Step& prev = steps_[i - 1];
            if (step.timestamp < prev.timestamp) error(Code::NON_MONOTONIC_TS, i);
            if (step.turn_index <= prev.turn_index) error(Code::NON_MONOTONIC_TURN, i);
        }

        if (step.role == Role::tool_call || step.role == Role::tool_result) {
            if (phase_ != Phase::in_turn) error(Code::INVALID_SEQUENCE, i);
            if (step.role == Role::tool_call) check_call(i, step);
            else check_result(i, step);
            return;
        }

        const bool empty_answer = step.role == Role::assistant && blank(step.text);
        const bool last = i + 1 == steps_.size();
        close_block(i, last && empty_answer);
        switch (step.role) {
        case Role::system:
            if (phase_ != Phase::preamble) error(Code::INVALID_SEQUENCE, i);
            break;
        case Role::user:
            if (phase_ == Phase::in_turn) error(Code::INVALID_SEQUENCE, i);
            phase_ = Phase::in_turn;
            break;
        case Role::assistant:
            if (phase_ != Phase::in_turn) error(Code::INVALID_SEQUENCE, i);
            if (empty_answer) {
                issue(Code::EMPTY_TERMINAL, i);
                if (!last) corrupt_ = true;
            } else {
                complete_ = i + 1;
            }
            phase_ = Phase::answered;
            break;
        default:
            error(Code::INVALID_STEP, i);
        }
    }

public:
    Verifier(std::span<const Step> steps, const Options& options,
             std::span<Diagnostic> output) noexcept
        : steps_(steps), options_(options), output_(output), ledger_(steps) {}

    Report run() noexcept {
        report_.input_steps = steps_.size();
        for (std::size_t i = 0; i < steps_.size(); ++i) visit(i);
        close_block(steps_.size(), true);
        if (steps_.empty() || steps_.back().role != Role::assistant)
            issue(Code::EMPTY_TERMINAL, steps_.size());

        if (report_.issue_count == 0) {
            report_.verdict = Verdict::accepted;
            report_.kept_steps = steps_.size();
        } else if (!corrupt_ && complete_ != 0 && options_.mode == Mode::trim_incomplete_turn) {
            report_.verdict = Verdict::repaired;
            report_.kept_steps = complete_;
        }
        return report_;
    }
};

} // namespace

std::string_view code_name(Code code) noexcept {
    static constexpr std::array names{
        "ORPHAN_CALL", "STRAY_RESULT", "INVALID_JSON_ARGS", "SCHEMA_MISMATCH",
        "NON_MONOTONIC_TS", "NON_MONOTONIC_TURN", "EMPTY_TERMINAL", "DUPLICATE_CALL",
        "INVALID_STEP", "INVALID_SEQUENCE", "JSON_DEPTH_LIMIT"
    };
    static_assert(names.size() == code_count);
    const auto i = static_cast<std::size_t>(code);
    return i < names.size() ? names[i] : "UNKNOWN";
}

Report verify(std::span<const Step> steps, const Options& options,
              std::span<Diagnostic> diagnostics) noexcept {
    return Verifier(steps, options, diagnostics).run();
}

void DatasetHealth::add(const Report& report) noexcept {
    ++trajectories;
    switch (report.verdict) {
    case Verdict::accepted: ++accepted; break;
    case Verdict::repaired: ++repaired; break;
    case Verdict::rejected: ++rejected; break;
    }
    input_steps += report.input_steps;
    kept_steps += report.kept_steps;
    for (std::size_t i = 0; i < code_count; ++i) {
        issues.values[i] += report.issues.values[i];
        affected.values[i] += report.issues.values[i] != 0;
    }
}

} // namespace train_trace
