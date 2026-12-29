#pragma once

#include <array>
#include <bitset>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace traj {

class Redactor {
public:
    explicit Redactor(bool defaults = true);
    void literal(std::string key, std::string replacement = "[REDACTED]");
    void prefix(std::string key, std::string replacement = "[REDACTED]");
    void pattern(std::string_view expression, std::string replacement = "[REDACTED]");
    // Append cleaned bytes to output, returning the number of replacements.
    std::size_t append(std::string_view input, std::string& output) const;

private:
    using Class = std::bitset<128>;
    struct Rule {
        std::string key, replacement;
        std::vector<Class> pattern;
        bool prefix = false, repeat = false;
        std::size_t match(std::string_view text) const;
    };
    void add(Rule rule);
    std::vector<Rule> rules_;
    std::array<std::vector<std::size_t>, 256> first_;
    std::array<unsigned char, 65536> pairs_{};
};

} // namespace traj
