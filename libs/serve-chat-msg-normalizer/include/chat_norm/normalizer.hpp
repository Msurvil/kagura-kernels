#pragma once

#include "chat_norm/message.hpp"

#include <deque>
#include <string>
#include <vector>

namespace chat_norm {

enum class OrphanPolicy { Reject, Drop };
enum class SameRolePolicy { Merge, Reject };

struct NormalizeOptions {
    OrphanPolicy orphans{OrphanPolicy::Reject};
    SameRolePolicy same_role{SameRolePolicy::Merge};
};

class Normalizer {
public:
    // Returned views last until the next call. Input strings must also stay alive.
    [[nodiscard]] History normalize(std::span<const Message> input, NormalizeOptions options = {}) &;

private:
    struct Call {
        std::string_view id;
        std::size_t index;
    };

    Status pair_tools(std::span<const Message> input, OrphanPolicy policy);
    void append_text(std::string_view text, std::string_view separator);

    std::vector<Call> calls_;
    std::vector<unsigned char> keep_;
    std::vector<Message> messages_;
    // Growing the pool must not invalidate views of short merged strings.
    std::deque<std::string> joined_;
    std::size_t used_{};
    std::size_t last_join_{no_index};
};

} // namespace chat_norm
