#pragma once

#include "moe/planner.hpp"

#include <string>
#include <string_view>

namespace moe {

// Both directions check shape, labels, and budgets against the supplied problem.
std::string to_json(const Problem&, const Plan&);
std::string to_csv(const Problem&, const Plan&);
Plan from_json(const Problem&, std::string_view);
Plan from_csv(const Problem&, std::string_view);

struct Change {
    std::size_t layer;
    std::size_t expert;
    Assignment before;
    Assignment after;
    bool operator==(const Change&) const = default;
};

std::vector<Change> diff(const Problem&, const Plan& before, const Plan& after);

} // namespace moe
