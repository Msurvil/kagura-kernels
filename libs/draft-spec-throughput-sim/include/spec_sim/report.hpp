#pragma once

#include "spec_sim/model.hpp"

#include <iosfwd>
#include <string_view>

namespace spec_sim {

struct Regime {
    std::string_view name;
    Acceptance acceptance;
};

enum class Format { csv, markdown };

void write_pareto(std::ostream& out, Format format, Hardware hardware,
                  std::span<const Tree> grid, std::span<const Regime> regimes,
                  bool frontier_only = false);

} // namespace spec_sim
