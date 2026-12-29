#pragma once

#include "prefill/memory_model.hpp"

#include <limits>

namespace prefill::detail {

constexpr auto max_value = (std::numeric_limits<std::uint64_t>::max)();

inline bool add(std::uint64_t x, std::uint64_t y, std::uint64_t& out) noexcept {
    if (y > max_value - x) {
        return false;
    }
    out = x + y;
    return true;
}

inline bool multiply(std::uint64_t x, std::uint64_t y, std::uint64_t& out) noexcept {
    if (x != 0 && y > max_value / x) {
        return false;
    }
    out = x * y;
    return true;
}

inline bool valid(const MemoryModel& model) noexcept {
    return model.kv_page_tokens != 0 &&
           (model.attention == AttentionMode::flash_tiled ||
            model.attention == AttentionMode::materialized);
}

inline std::uint64_t pages(std::uint64_t tokens, std::uint64_t page_tokens) noexcept {
    return tokens / page_tokens + (tokens % page_tokens != 0);
}

inline bool kv_growth(const MemoryModel& model, std::uint64_t start, std::uint64_t end,
                      std::uint64_t& bytes) noexcept {
    const auto new_pages = pages(end, model.kv_page_tokens) - pages(start, model.kv_page_tokens);
    return multiply(new_pages, model.kv_page_bytes, bytes);
}

} // namespace prefill::detail
