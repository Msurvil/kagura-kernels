#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace traj {

enum class Role : std::uint8_t { user, assistant, tool_call, tool_result };
std::string_view role_name(Role role);

struct TurnView {
    Role role;
    std::string_view content;
};

struct Limits {
    std::size_t line_bytes = 8 * 1024 * 1024;
    std::size_t max_turns = 4096;
    std::size_t min_turns = 2;
    std::size_t min_bytes = 8;
    std::size_t tool_bytes = 64 * 1024;
};

enum class Reject { none, malformed, incomplete, failed, too_short, oversized };

class Parser {
public:
    // Successful results borrow the input and parser scratch until the next parse.
    Reject parse(std::string_view line, const Limits& limits = {});
    std::span<const TurnView> turns() const { return turns_; }

private:
    std::vector<TurnView> turns_;
    std::deque<std::string> scratch_;
};

} // namespace traj
