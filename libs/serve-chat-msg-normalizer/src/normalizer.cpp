#include "chat_norm/normalizer.hpp"

#include <algorithm>

namespace chat_norm {
namespace {

bool valid_fields(const Message& message) {
    switch (message.role) {
    case Role::System:
    case Role::User:
    case Role::Assistant:
        return message.call_id.empty() && message.image_tokens == 0;
    case Role::ToolCall:
    case Role::ToolResult:
        return !message.call_id.empty() && message.image_tokens == 0;
    case Role::ImagePlaceholder:
        return message.call_id.empty() && !message.content.empty();
    }
    return false;
}

} // namespace

Status Normalizer::pair_tools(std::span<const Message> input, OrphanPolicy policy) {
    calls_.clear();
    keep_.assign(input.size(), 1);
    for (std::size_t i = 0; i < input.size(); ++i) {
        const auto& message = input[i];
        if (!valid_fields(message)) {
            return {Error::InvalidMessage, i};
        }
        if (message.role == Role::ToolCall) {
            calls_.push_back({message.call_id, i});
            keep_[i] = 0;
        }
    }

    // A sorted, reusable index also catches duplicate IDs across different turns.
    std::sort(calls_.begin(), calls_.end(), [](const Call& left, const Call& right) {
        return left.id == right.id ? left.index < right.index : left.id < right.id;
    });
    for (std::size_t i = 1; i < calls_.size(); ++i) {
        if (calls_[i - 1].id == calls_[i].id) {
            return {Error::DuplicateCall, calls_[i].index};
        }
    }

    std::size_t batch = no_index;
    bool in_calls = false;
    for (std::size_t i = 0; i < input.size(); ++i) {
        const auto& message = input[i];
        switch (message.role) {
        case Role::System:
            continue;
        case Role::ToolCall:
            if (!in_calls) {
                batch = i;
            }
            break;
        case Role::ToolResult: {
            const auto call = std::lower_bound(calls_.begin(), calls_.end(), message.call_id,
                [](const Call& item, std::string_view id) { return item.id < id; });
            // Only the immediately preceding run of calls may supply this result.
            if (batch == no_index || call == calls_.end() || call->id != message.call_id ||
                call->index < batch || call->index >= i) {
                keep_[i] = 0;
                if (policy == OrphanPolicy::Reject) {
                    return {Error::OrphanResult, i};
                }
            } else if (keep_[call->index]) {
                return {Error::DuplicateResult, i};
            } else {
                keep_[call->index] = 1;
            }
            break;
        }
        default:
            batch = no_index;
            break;
        }
        in_calls = message.role == Role::ToolCall;
    }
    if (policy == OrphanPolicy::Reject) {
        for (const auto& call : calls_) {
            if (!keep_[call.index]) {
                return {Error::OrphanCall, call.index};
            }
        }
    }
    return {};
}

void Normalizer::append_text(std::string_view text, std::string_view separator) {
    auto& current = messages_.back().content;
    if (last_join_ != messages_.size() - 1) {
        if (used_ == joined_.size()) {
            joined_.emplace_back();
        }
        joined_[used_++].assign(current);
        last_join_ = messages_.size() - 1;
    }
    auto& joined = joined_[used_ - 1];
    joined.append(separator);
    joined.append(text);
    current = joined;
}

History Normalizer::normalize(std::span<const Message> input, NormalizeOptions options) & {
    if ((options.orphans != OrphanPolicy::Reject && options.orphans != OrphanPolicy::Drop) ||
        (options.same_role != SameRolePolicy::Merge && options.same_role != SameRolePolicy::Reject)) {
        return History({Error::InvalidOptions});
    }
    if (const auto status = pair_tools(input, options.orphans); !status) {
        return History(status);
    }

    messages_.clear();
    messages_.reserve(input.size());
    used_ = 0;
    last_join_ = no_index;
    for (const auto& message : input) {
        if (message.role == Role::System) {
            if (messages_.empty()) {
                messages_.push_back(message);
            } else {
                append_text(message.content, "\n\n");
            }
        }
    }

    std::size_t dropped = 0;
    bool seen_user = false;
    for (std::size_t i = 0; i < input.size(); ++i) {
        const auto& message = input[i];
        if (message.role == Role::System) {
            continue;
        }
        if (!keep_[i]) {
            ++dropped;
            continue;
        }
        if (message.role == Role::User || message.role == Role::ImagePlaceholder) {
            seen_user = true;
        } else if (!seen_user) {
            return History({Error::ExpectedUser, i});
        }

        if ((message.role == Role::User || message.role == Role::Assistant) &&
            !messages_.empty() && messages_.back().role == message.role) {
            if (options.same_role == SameRolePolicy::Reject) {
                return History({Error::RepeatedRole, i});
            }
            append_text(message.content, "\n");
        } else {
            messages_.push_back(message);
        }
    }
    return History(messages_, dropped);
}

} // namespace chat_norm
