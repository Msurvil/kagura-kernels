#include "l2prefetch/tuner.hpp"

#include <charconv>

namespace l2prefetch {
namespace {

constexpr std::string_view header = "l2prefetch-v1\n";

bool consume(std::string_view& text, std::string_view prefix) noexcept {
    if (!text.starts_with(prefix)) {
        return false;
    }
    text.remove_prefix(prefix.size());
    return true;
}

bool number(std::string_view& text, std::size_t& value) noexcept {
    if (text.empty()) {
        return false;
    }
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || (text.front() == '0' && parsed.ptr != text.data() + 1)) {
        return false;
    }
    text.remove_prefix(static_cast<std::size_t>(parsed.ptr - text.data()));
    return true;
}

} // namespace

std::string StridePrefetchTuner::save_profile() const {
    std::string result(header);
    for (auto stride : block_strides) {
        result += std::to_string(stride);
        result += ' ';
        if (!ready(stride)) {
            result += "-\n";
            continue;
        }
        const auto setting = best(stride);
        result += hint_name(setting.hint);
        result += ' ';
        result += std::to_string(setting.dist_blocks);
        result += '\n';
    }
    return result;
}

bool StridePrefetchTuner::load_profile(std::string_view text) noexcept {
    if (!consume(text, header)) {
        return false;
    }
    decltype(states_) replacement{};
    for (std::size_t i = 0; i < block_strides.size(); ++i) {
        std::size_t stride = 0;
        if (!number(text, stride) || stride != block_strides[i] || !consume(text, " ")) {
            return false;
        }
        if (consume(text, "-\n")) {
            continue;
        }
        const auto name = text.substr(0, text.find(' '));
        text.remove_prefix(name.size());
        std::size_t distance = 0;
        if (!consume(text, " ") || !number(text, distance) || !consume(text, "\n")) {
            return false;
        }
        auto& state = replacement[i];
        for (std::size_t j = 0; j < candidates.size(); ++j) {
            if (name == hint_name(candidates[j].hint) && distance == candidates[j].dist_blocks) {
                state.winner = j;
                state.ready = true;
                state.skip = probe_period - 1;
                break;
            }
        }
        if (!state.ready) {
            return false;
        }
    }
    if (!text.empty()) {
        return false;
    }
    states_ = replacement;
    return true;
}

} // namespace l2prefetch
