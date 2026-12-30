#pragma once

#include "chaos/server.hpp"

#include <string>

namespace chaos {

std::string encode_script(const Script& script);
Script decode_script(std::string_view json);

struct ShrinkResult {
    Script script;
    Report before;
    Report after;
    std::size_t probes = 0;
};

// The input must fail the oracle. The output reproduces the same set of
// violations and removing any single remaining client changes that set.
ShrinkResult shrink_seed_event_subset(const Script& input);

} // namespace chaos
