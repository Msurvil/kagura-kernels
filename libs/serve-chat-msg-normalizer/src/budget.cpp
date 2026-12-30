#include "chat_norm/budget.hpp"
#include "render_detail.hpp"

#include <algorithm>
#include <array>

namespace chat_norm {
namespace {

using Entries = std::span<const RenderedMessage>;

struct Window {
    std::size_t first;
    std::size_t tokens;
    std::size_t omitted;

    // The only operation that moves the cutoff consumes a full user-led exchange.
    void drop_oldest(Entries entries) {
        do {
            tokens -= entries[first++].tokens;
        } while (first < entries.size() && !entries[first].starts_exchange);
        ++omitted;
    }
};

struct Requests {
    std::array<std::string_view, 3> lines{};
    std::size_t count{};

    void remember(Entries exchange) {
        for (const auto& entry : exchange) {
            if (entry.message.role != Role::User) {
                continue;
            }
            auto text = entry.message.content;
            const auto start = text.find_first_not_of(" \n\r\t");
            if (start != std::string_view::npos) {
                text.remove_prefix(start);
                lines[2] = lines[1];
                lines[1] = lines[0];
                lines[0] = text.substr(0, text.find_first_of("\r\n"));
                count = std::min(count + 1, lines.size());
                break;
            }
        }
    }

    void append(std::string& summary, std::size_t take) const {
        summary.append("[Earlier requests]");
        while (take != 0) {
            auto line = lines[--take];
            summary.append("\n- ");
            if (line.size() <= 64) {
                summary.append(line);
            } else {
                // Keep complete code points when the request is UTF-8.
                std::size_t end = 61;
                while (end > 0 && (static_cast<unsigned char>(line[end]) & 0xc0U) == 0x80U) {
                    --end;
                }
                summary.append(line.substr(0, end));
                summary.append("...");
            }
        }
    }
};

} // namespace

Prompt BudgetTruncator::truncate(const Prompt& input, Budget budget) & {
    if (!input.status()) {
        return input;
    }
    const auto limit = budget.max_prompt_tokens;
    if (budget.strategy != Strategy::KeepSystemAndRecent &&
        budget.strategy != Strategy::SlidingSummaryWindow) {
        return Prompt({Error::InvalidOptions});
    }
    if (input.total_tokens() <= limit) {
        return input;
    }

    const auto entries = input.messages();
    const bool has_system = entries.front().message.role == Role::System;
    const auto system_cost = has_system ? entries.front().tokens : 0;
    if (system_cost > limit) {
        return Prompt({Error::SystemTooLarge, 0});
    }

    const bool sliding = budget.strategy == Strategy::SlidingSummaryWindow &&
                         budget.max_summary_tokens != 0;
    Requests requests;
    const std::size_t start = has_system ? 1 : 0;
    Window window{start, input.total_tokens() - system_cost, input.omitted_exchanges()};
    auto advance = [&] {
        const auto previous = window.first;
        window.drop_oldest(entries);
        if (input.summarized() && previous == start) {
            --window.omitted; // Discarding a previous summary loses no original exchange.
        } else if (sliding) {
            requests.remember(entries.subspan(previous, window.first - previous));
        }
    };
    while (window.tokens > limit - system_cost) {
        advance();
    }
    const auto greedy = window;

    messages_.clear();
    text_.clear();
    if (has_system) {
        messages_.push_back(entries.front());
        text_.append(input.text().substr(0, entries.front().bytes));
    }
    const auto system_bytes = text_.size();
    std::size_t prefix_tokens = system_cost;
    // An extractive summary stays at user priority and never changes system text.
    // Try shorter summaries before sliding forward, always keeping the newest turn.
    if (sliding) {
        while (window.first < entries.size()) {
            const auto available = limit - system_cost - window.tokens;
            const auto allowance = std::min(available, budget.max_summary_tokens);
            for (auto take = requests.count; take > 0; --take) {
                summary_.clear();
                requests.append(summary_, take);
                const Message excerpt[] = {{Role::User, summary_}, {Role::Assistant, "[Replies omitted]"}};
                text_.resize(system_bytes);
                const auto request = detail::append_message(text_, excerpt, 0, input.style_);
                const auto reply = detail::append_message(text_, excerpt, 1, input.style_);
                if (request && reply && request->tokens <= allowance &&
                    reply->tokens <= allowance - request->tokens) {
                    messages_.push_back(*request);
                    messages_.push_back(*reply);
                    prefix_tokens += request->tokens + reply->tokens;
                    break;
                }
            }
            if (messages_.size() > start || available >= budget.max_summary_tokens) {
                break;
            }
            advance();
        }
    }

    const bool added_summary = messages_.size() > start;
    if (!added_summary) {
        window = greedy;
        text_.resize(system_bytes);
    }

    const auto suffix = entries.subspan(window.first);
    const auto offset = suffix.empty() ? input.text().size() : suffix.front().offset;
    const auto recent = input.text().substr(offset);
    const auto prefix_bytes = text_.size();
    std::string_view text = recent;
    if (prefix_bytes != 0) {
        text_.append(recent);
        text = text_;
    }
    messages_.reserve(messages_.size() + suffix.size());
    for (auto entry : suffix) {
        entry.offset = prefix_bytes + (entry.offset - offset);
        messages_.push_back(entry);
    }
    return Prompt(input.style_, text, messages_, prefix_tokens + window.tokens,
                  window.omitted, added_summary);
}

} // namespace chat_norm
