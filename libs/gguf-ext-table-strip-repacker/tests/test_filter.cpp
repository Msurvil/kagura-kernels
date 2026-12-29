#include "harness.hpp"

namespace {

bool reference(std::string_view pattern, std::string_view name) {
    if (pattern.empty()) return name.empty();
    if (pattern[0] == '*') {
        for (std::size_t n = 0; n <= name.size(); ++n)
            if (reference(pattern.substr(1), name.substr(n))) return true;
        return false;
    }
    return !name.empty() && pattern[0] == name[0] &&
           reference(pattern.substr(1), name.substr(1));
}

std::vector<std::string> words(std::string_view alphabet, int depth) {
    std::vector<std::string> result{""};
    if (depth > 0) {
        for (const auto& suffix : words(alphabet, depth - 1))
            for (char c : alphabet) result.push_back(c + suffix);
    }
    return result;
}

} // namespace

int main() {
    gguf::StripFilter rules;
    CHECK(!rules.matches("ext"));
    rules.add_exact("a*b");
    rules.add_prefix("ext.");
    rules.add_glob("blk.*.lookup**.weight");
    CHECK(rules.matches("a*b") && !rules.matches("ab"));
    CHECK(rules.matches("ext.") && rules.matches("ext.lookup"));
    CHECK(!rules.matches("EXT.lookup") && !rules.matches("some.ext.lookup"));
    CHECK(rules.matches("blk.1.lookup_extra.weight") && rules.matches("blk..lookup.weight"));
    CHECK(!rules.matches("blk.1.lookup.weight.tail"));
    const auto names = words("ab", 6);
    for (const auto& pattern : words("ab*", 5)) {
        gguf::StripFilter rule;
        rule.add_glob(pattern);
        for (const auto& name : names)
            CHECK(rule.matches(name) == reference(pattern, name));
    }
}
